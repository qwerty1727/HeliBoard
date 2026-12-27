package helium314.keyboard.latin.inputlogic;

import android.text.InputType;
import android.view.inputmethod.EditorInfo;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import helium314.keyboard.latin.RichInputConnection;

/**
 * Russian automatic comma insertion (MVP 1.3 — conservative).
 *
 * Known limitations (by design):
 * - addAfter works only at the start or after . ! ? , ; or a new line
 * - introductory phrases wait for the next word before the closing comma
 * - window is last 160 characters
 * - ^ is not reliable when the 160-char buffer is truncated
 *
 * Call tryInsertAfterSpace() AFTER ordinary space is committed.
 * Call tryUndoOnBackspace() BEFORE normal Backspace handling.
 * Call clearUndo() on selection change / startInput / layout switch.
 */
public final class RussianCommaAutocorrect {

    private static final int FLAGS =
            Pattern.CASE_INSENSITIVE | Pattern.UNICODE_CASE;

    private enum Position {
        BEFORE,  // insert ", " before the matched group
        AFTER    // insert "," after the matched group
    }

    private static final class Rule {
        final Pattern pattern;
        final int group;
        final Position position;

        Rule(String regex, int group, Position position) {
            this.pattern = Pattern.compile(regex, FLAGS);
            this.group = group;
            this.position = position;
        }
    }

    private static final List<Rule> RULES = new ArrayList<>();

    private String undoOriginal;
    private String undoInserted;
    private int undoCursor = -1;

    private static final String WORD = "[\\p{L}][\\p{L}-]*";
    private static final String WORD_START = "(?<![\\p{L}-])";
    private static final String WORD_END = "(?![\\p{L}-])";
    private static final String SENTENCE_START = "(?:^|[.!?\\n]\\s*)";
    private static final String CLAUSE_START = "(?:^|[.!?\\n]\\s*|[,;]\\s+)";

    // After these words a comma before the next phrase is usually wrong:
    // "не потому что", "и если", "сразу после того как"
    private static final String NO_COMMA_AFTER =
            "и|а|но|да|или|ни|не|что|как|вот|это|именно|только|лишь|просто|даже|" +
            "уж|ещё|еще|хотя|сразу|прямо|задолго|незадолго|" +
            "в|во|на|с|со|к|ко|у|о|об|по|за|из|для|без|от|до|под|над|при|про|через";

    private static final String ANY_WORD = anyWordExcept(NO_COMMA_AFTER);

    static {
        addIntroductoryRules();
        addConjunctionRules();
        addRelativeRules();
        addCompoundRules();
    }

    private static String anyWordExcept(String words) {
        return "(?!(?:" + words + ")" + WORD_END + ")" + WORD;
    }

    /** Comma after an introductory phrase, once the next word shows it is safe. */
    private static void addAfter(String start, String expression, String notBefore) {
        String regex = start + "(" + expression + ") " +
                "(?!(?:" + notBefore + ") )" + WORD + " $";
        RULES.add(new Rule(regex, 1, Position.AFTER));
    }

    /** Comma before the trigger, as soon as it is followed by a space. */
    private static void addBefore(String previous, String trigger) {
        String regex = WORD_START + "(" + previous + ") (" + trigger + ") $";
        RULES.add(new Rule(regex, 2, Position.BEFORE));
    }

    /** Same, but waits for the next word to rule out set phrases. */
    private static void addBeforeUnless(String previous, String trigger, String notBefore) {
        String regex = WORD_START + "(" + previous + ") (" + trigger + ") " +
                "(?!(?:" + notBefore + ") )" + WORD + " $";
        RULES.add(new Rule(regex, 2, Position.BEFORE));
    }

    private static void addIntroductoryRules() {
        addAfter(CLAUSE_START,
                "во-первых|во-вторых|в-третьих|в-четвёртых|в-четвертых|" +
                "к сожалению|к счастью|к несчастью|" +
                "честно говоря|по правде говоря|иначе говоря|короче говоря|" +
                "строго говоря|собственно говоря|кстати говоря|" +
                "одним словом|между прочим|по крайней мере|скорее всего|" +
                "по-моему|по-твоему|по-нашему|по-видимому|" +
                "по всей видимости|по всей вероятности|таким образом|" +
                "следовательно|итак|с одной стороны|с другой стороны",
                "же|ли|бы");

        addAfter(CLAUSE_START,
                "конечно|наверное|наверно|возможно|может быть|вероятно|видимо|" +
                "например|кстати|впрочем|безусловно|разумеется|пожалуй|значит",
                "же|ли|бы");

        addAfter(SENTENCE_START, "короче", "говоря|всех|чем|на|не");
        addAfter(SENTENCE_START, "ладно", "уж|бы|тебе|вам");
        addAfter(SENTENCE_START, "привет|здравствуй|здравствуйте",
                "всем|всей|тебе|вам|от|из|и");

        // Mid-sentence phrases that are almost always introductory.
        // The closing comma is added by the addAfter rule above.
        addBefore(ANY_WORD,
                "скорее всего|к сожалению|к счастью|по-видимому|" +
                "по всей видимости|по крайней мере|честно говоря|между прочим");
    }

    private static void addConjunctionRules() {
        addBefore(ANY_WORD, "но|а|зато|однако|чтобы|чтоб|если|поскольку");
        addBefore(ANY_WORD,
                "потому что|оттого что|из-за того что|несмотря на то что|" +
                "благодаря тому что|ввиду того что|" +
                "после того как|перед тем как|с тех пор как|в то время как|" +
                "до того как|прежде чем|то есть|так что");

        // "сделай так как надо" is not the conjunction "так как"
        addBefore(anyWordExcept(NO_COMMA_AFTER +
                "|сделай|сделал|сделала|сделать|делай|делать|делаю|было|всё|все"),
                "так как");

        // "хотя бы" takes no comma
        addBeforeUnless(ANY_WORD, "хотя", "бы");

        addBefore(
                "думаю|думаешь|думает|думаем|думал|думала|думают|" +
                "знаю|знаешь|знает|знаем|знаете|знают|знал|знала|" +
                "понимаю|понимаешь|понимает|понял|поняла|" +
                "сказал|сказала|сказали|говорит|говорил|говорила|говорят|" +
                "пишет|писал|писала|считаю|считает|надеюсь|боюсь|кажется|" +
                "вижу|видел|видела|слышал|слышала|помню|забыл|забыла|" +
                "уверен|уверена|рад|рада|жаль|главное|факт",
                "что"
        );

        // "всё что угодно", "не то что" take no comma
        addBeforeUnless("(?<!не )(?:то|всё|все)", "что", "угодно|попало|ли");

        addBefore(
                "знаю|знаешь|понимаю|понимаешь|скажи|скажите|напиши|покажи|" +
                "объясни|объясните|интересно|спроси|посмотри",
                "кто|где|куда|откуда|когда|почему|зачем|сколько|как"
        );
    }

    private static void addRelativeRules() {
        // "один из которых" takes the comma before "один"
        addBefore(anyWordExcept(NO_COMMA_AFTER +
                "|один|одна|одно|одни|каждый|каждая|многие|некоторые|" +
                "большинство|часть|все|оба|обе"),
                "(?:(?:в|на|с|к|у|о|по|за|из|для|без|от|до|под|над|при|про|через) )?" +
                "(?:который|которая|которое|которые|которого|которой|которому|" +
                "которым|котором|которую|которых|которыми)");

        addBefore(
                "тот|та|те|тех|тем|того|тому|каждый|каждая|каждое|каждые",
                "кто"
        );
        addBefore("там|туда|оттуда|везде|место|дом|город", "где|куда|откуда");
        addBefore("тогда", "когда");
        addBefore("такой же|такая же|такое же|такие же", "как");
    }

    /**
     * "мы делали клавиатуру, и ты забыл": two "pronoun + past verb" parts
     * joined by "и". Skipped when the sentence has a shared word or a
     * subordinate clause ("когда я пришел и он ушел").
     */
    private static void addCompoundRules() {
        String pronoun = WORD_START + "(?:я|ты|он|она|оно|мы|вы|они)" + WORD_END;
        String pastVerb = "[\\p{L}]+(?:л|ла|ло|ли|лся|лась|лось|лись)" + WORD_END;
        String inSentence = "[^.!?\\n]*";
        String shared = WORD_START +
                "(?:когда|если|что|чтобы|пока|хотя|где|как|или|который|которая|" +
                "которое|которые|вчера|сегодня|утром|вечером|ночью|днём|днем|" +
                "там|здесь|тут|тогда)" + WORD_END;

        String regex =
                "(?:^|[.!?\\n])(?!" + inSentence + shared + ")" + inSentence + "?" +
                pronoun + " (?:" + WORD + " ){0,3}?" + pastVerb +
                inSentence + "? (и) " + pronoun +
                " (?:(?:уже|тоже|не|всё|все|сразу) )?" + pastVerb + " $";
        RULES.add(new Rule(regex, 1, Position.BEFORE));
    }

    private static boolean isRussian(Locale locale) {
        return locale != null
                && "ru".equalsIgnoreCase(locale.getLanguage());
    }

    private static boolean isAllowedEditor(EditorInfo info) {
        if (info == null) return false;

        int inputClass = info.inputType & InputType.TYPE_MASK_CLASS;
        if (inputClass != InputType.TYPE_CLASS_TEXT) return false;

        int variation = info.inputType & InputType.TYPE_MASK_VARIATION;

        return variation != InputType.TYPE_TEXT_VARIATION_PASSWORD
                && variation != InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
                && variation != InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD
                && variation != InputType.TYPE_TEXT_VARIATION_URI
                && variation != InputType.TYPE_TEXT_VARIATION_EMAIL_ADDRESS
                && variation != InputType.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS;
    }

    /**
     * Call only after an ordinary space has already been inserted.
     */
    public boolean tryInsertAfterSpace(
            RichInputConnection connection,
            EditorInfo editorInfo,
            Locale subtypeLocale,
            boolean isOrdinarySpace
    ) {
        if (connection == null || !isOrdinarySpace
                || !isRussian(subtypeLocale)
                || !isAllowedEditor(editorInfo)) {
            clearUndo();
            return false;
        }

        CharSequence before = connection.getTextBeforeCursor(160, 0);
        if (before == null || before.length() == 0) {
            clearUndo();
            return false;
        }

        String text = before.toString();

        if (text.length() < 2
                || !text.endsWith(" ")
                || text.endsWith("  ")) {
            clearUndo();
            return false;
        }

        char previous = text.charAt(text.length() - 2);
        if (previous == ',' || previous == ';' || previous == ':'
                || previous == '.' || previous == '!' || previous == '?') {
            clearUndo();
            return false;
        }

        for (Rule rule : RULES) {
            Matcher matcher = rule.pattern.matcher(text);
            if (!matcher.find()) continue;

            // Safety: match must end exactly at the cursor position
            if (matcher.end() != text.length()) continue;

            int groupStart = matcher.start(rule.group);
            int groupEnd   = matcher.end(rule.group);

            int replaceStart;
            String replacement;

            if (rule.position == Position.BEFORE) {
                replaceStart = groupStart - 1;
                if (replaceStart < 0 || text.charAt(replaceStart) != ' ') {
                    continue;
                }
                replacement = ", " + text.substring(groupStart);
            } else {
                replaceStart = groupEnd;
                replacement = "," + text.substring(groupEnd);
            }

            String original = text.substring(replaceStart);

            connection.deleteTextBeforeCursor(original.length());
            connection.commitText(replacement, 1);

            undoOriginal = original;
            undoInserted = replacement;
            undoCursor = connection.getExpectedSelectionEnd();

            return true;
        }

        clearUndo();
        return false;
    }

    /**
     * Call before normal Backspace handling.
     * Returns true only if the immediately preceding auto-comma was undone.
     */
    public boolean tryUndoOnBackspace(RichInputConnection connection) {
        if (connection == null || undoInserted == null || undoOriginal == null) {
            clearUndo();
            return false;
        }

        if (connection.getExpectedSelectionEnd() != undoCursor) {
            clearUndo();
            return false;
        }

        CharSequence before =
                connection.getTextBeforeCursor(undoInserted.length(), 0);

        if (before == null || !undoInserted.contentEquals(before)) {
            clearUndo();
            return false;
        }

        connection.deleteTextBeforeCursor(undoInserted.length());
        connection.commitText(undoOriginal, 1);

        clearUndo();
        return true;
    }

    public void clearUndo() {
        undoOriginal = null;
        undoInserted = null;
        undoCursor = -1;
    }
}
