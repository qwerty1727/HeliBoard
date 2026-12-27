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
 * Russian automatic comma insertion (MVP 1.0 — conservative).
 *
 * Known limitations (by design):
 * - addAfter works only after ^ / . ! ? , ;
 * - addBefore requires the next word after the trigger to already be typed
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
    private static final String END_WORD = "(" + WORD + " )$";

    static {
        addIntroductoryRules();
        addConjunctionRules();
        addRelativeRules();
    }

    private static void addAfter(String expression) {
        String regex =
                "(?:^|[.!?]\\s+|,\\s+|;\\s+)(" + expression + ") " +
                END_WORD;
        RULES.add(new Rule(regex, 1, Position.AFTER));
    }

    private static void addBefore(String previous, String trigger) {
        // No leading (?s).* — match only near the cursor (suffix + $)
        String regex =
                "\\b(" + previous + ") (" + trigger + ") " +
                END_WORD;
        RULES.add(new Rule(regex, 2, Position.BEFORE));
    }

    private static void addIntroductoryRules() {
        addAfter("во-первых|во-вторых|в-третьих|в-четвёртых|в-четвертых");
        addAfter("к сожалению|к счастью");
        addAfter("честно говоря|по правде говоря");
        addAfter("одним словом|иначе говоря");
        addAfter("между прочим");
        addAfter("по крайней мере");
    }

    private static void addConjunctionRules() {
        addBefore(WORD, "потому что");
        addBefore(WORD, "оттого что");
        addBefore(WORD, "из-за того что");
        addBefore(WORD, "несмотря на то что");

        addBefore(
                "думаю|думаешь|думает|думал|думала|думают|" +
                "знаю|знаешь|знает|знаем|знаете|знают|" +
                "понимаю|понимаешь|понимает|понял|поняла|" +
                "сказал|сказала|сказали|говорит|говорил|говорила|" +
                "надеюсь|боюсь|считаю|кажется|вижу|помню",
                "что"
        );

        addBefore(
                "знаю|знаешь|понимаю|понимаешь|скажи|скажите|" +
                "объясни|объясните|интересно",
                "кто|где|куда|откуда|когда|почему|зачем|сколько"
        );
    }

    private static void addRelativeRules() {
        addBefore(
                "тот|та|те|тех|тем|того|тому|каждый|каждая|каждое|каждые",
                "кто"
        );

        addBefore(
                "там|туда|оттуда|везде",
                "где|куда|откуда"
        );

        addBefore("тогда", "когда");

        addBefore(
                "такой же|такая же|такое же|такие же",
                "как"
        );

        addBefore("лучше|хуже|больше|меньше|выше|ниже", "чем");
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
