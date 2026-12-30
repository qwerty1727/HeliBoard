// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin.inputlogic;

import android.content.res.AssetManager;
import android.text.InputType;
import android.util.Log;
import android.view.inputmethod.EditorInfo;

import java.io.BufferedInputStream;
import java.io.InputStream;
import java.util.concurrent.Callable;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Locale;

import helium314.keyboard.latin.RichInputConnection;

/**
 * Russian automatic comma insertion with a small on-device neural network ({@link CommaModel}).
 * <p>
 * After each space it may add a comma before one of the last three words. After . ! ? it looks
 * at the finished sentence once more. A comma the user deleted is not offered again.
 * Backspace has no special meaning after an insertion.
 */
public final class RussianCommaAutocorrect {

    private static final String TAG = "RussianComma";
    private static final String ASSET = "ru_commas.bin";
    private static final int CONTEXT_CHARS = 1000;
    private static final int MAX_WORDS = 64;
    private static final int MAX_MEMORY = 40;
    private static final String SENTENCE_END = ".!?…";
    /** Punctuation the model does not see at all. */
    private static final String IGNORED = "«»\"'“”„()[]{}<>`´‘’";
    private static final String NUMBER_SUFFIXES = "%°₽$€";

    private static volatile CommaModel sModel;
    private static boolean sLoading;
    private static final int MAX_LOAD_FAILURES = 3;
    private static int sGeneration;
    private static int sFailures;

    static final class Word {
        final int start;
        final int end;
        boolean comma;
        boolean other;

        Word(int start, int end) {
            this.start = start;
            this.end = end;
        }
    }

    /** A comma that was inserted once, so that it is not inserted again after being removed. */
    private static final class Inserted {
        final int position;
        final String context;

        Inserted(int position, String context) {
            this.position = position;
            this.context = context;
        }
    }

    private final List<Inserted> memory = new ArrayList<>();


    /** Loads the model in the background. Safe to call often. */
    public static synchronized void preload(final AssetManager assets) {
        if (assets != null) preload(() -> assets.open(ASSET));
    }

    /** Returns the loading thread, or null if there is nothing to load. */
    static synchronized Thread preload(final Callable<InputStream> source) {
        // A broken asset must not start a new thread on every space.
        if (sModel != null || sLoading || sFailures >= MAX_LOAD_FAILURES) return null;
        sLoading = true;
        final int generation = sGeneration;
        final Thread thread = new Thread(() -> {
            CommaModel model = null;
            try (InputStream stream = new BufferedInputStream(source.call(), 1 << 16)) {
                model = new CommaModel(stream);
            } catch (Exception | OutOfMemoryError e) {
                Log.e(TAG, "Could not load the comma model", e);
            } finally {
                finishLoading(generation, model);
            }
        }, TAG);
        thread.start();
        return thread;
    }

    private static synchronized void finishLoading(final int generation, final CommaModel model) {
        if (generation != sGeneration) return; // unloaded meanwhile
        sLoading = false;
        sModel = model;
        sFailures = model == null ? sFailures + 1 : 0;
    }

    static boolean isLoaded() {
        return sModel != null;
    }

    /** For tests. */
    static void setModel(CommaModel model) {
        sModel = model;
    }

    /** Frees the model and cancels a running load, the next {@link #preload} loads it again. */
    public static synchronized void unload() {
        sGeneration++;
        sLoading = false;
        sFailures = 0;
        sModel = null;
    }

    /** Removes the typed words the model keeps, to not recompute them at the next space. Main thread only. */
    public static void clearCache() {
        final CommaModel model = sModel;
        if (model != null) model.clearCache();
    }

    /** What {@link #clearCache} would remove. Main thread only. */
    public static List<String> cachedWords() {
        final CommaModel model = sModel;
        return model == null ? new ArrayList<>() : model.cachedWords();
    }

    /** Shift of the thresholds in logit space for the setting value, positive means fewer commas. */
    static float shift(String mode) {
        return "strict".equals(mode) ? 0.6f : "often".equals(mode) ? -0.6f : 0f;
    }

    /** Whether any step processed so far says there is a comma before word {@code gap}. */
    static boolean wantsComma(float[][] probability, float[] thresholds, int gap, float shift) {
        for (int lag = 0; lag < CommaModel.LAGS && gap + lag < probability.length; lag++) {
            double odds = thresholds[lag] / (1 - thresholds[lag]) * Math.exp(shift);
            if (probability[gap + lag][lag] > odds / (1 + odds)) return true;
        }
        return false;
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

    private static boolean isWordChar(char c) {
        return Character.isLetterOrDigit(c) || c == '\u0300' || c == '\u0301';
    }

    /** Words of the sentence which starts at {@code from} and ends before {@code to}. */
    /** "4%" or "20°" is one word, a comma may follow it. */
    private static boolean isNumberSuffix(String text, int i) {
        return i > 0 && NUMBER_SUFFIXES.indexOf(text.charAt(i)) >= 0 && Character.isDigit(text.charAt(i - 1));
    }

    /** The separator in "12,5" or "3.14" belongs to the number. */
    private static boolean isInsideNumber(String text, int i) {
        final char c = text.charAt(i);
        return (c == ',' || c == '.') && i > 0 && i + 1 < text.length()
                && Character.isDigit(text.charAt(i - 1)) && Character.isDigit(text.charAt(i + 1));
    }

    static List<Word> split(String text, int from, int to) {
        List<Word> words = new ArrayList<>();
        boolean comma = false;
        boolean other = false;
        int i = from;
        while (i < to) {
            char c = text.charAt(i);
            if (isWordChar(c)) {
                int end = i + 1;
                while (end < to && (isWordChar(text.charAt(end))
                        || text.charAt(end) == '-' && end + 1 < to && isWordChar(text.charAt(end + 1))
                        || isInsideNumber(text, end))) {
                    end++;
                }
                if (end < to && isNumberSuffix(text, end)) end++;
                Word word = new Word(i, end);
                word.comma = comma && !words.isEmpty();
                word.other = other && !words.isEmpty();
                words.add(word);
                comma = false;
                other = false;
                i = end;
            } else {
                if (c == ',') comma = true;
                else if (!Character.isWhitespace(c) && !Character.isSpaceChar(c) && IGNORED.indexOf(c) < 0) other = true;
                i++;
            }
        }
        return words;
    }

    /**
     * Call after a separator was typed.
     *
     * @return whether commas were inserted
     */
    public boolean onSeparator(
            RichInputConnection connection,
            EditorInfo editorInfo,
            Locale subtypeLocale,
            String mode
    ) {
        final CommaModel model = sModel;
        if (model == null || connection == null
                || !isRussian(subtypeLocale)
                || !isAllowedEditor(editorInfo)) {
            return false;
        }

        final CharSequence before = connection.getTextBeforeCursor(CONTEXT_CHARS, 0);
        if (before == null || before.length() < 2) return false;
        final String text = before.toString();
        final int cursor = connection.getExpectedSelectionEnd();
        forget(cursor);
        // Only one word in the field: a new message.
        if (text.length() < CONTEXT_CHARS && text.trim().indexOf(' ') < 0) memory.clear();

        // Either "word " or a finished sentence: "word." / "word? " / a line finished with Enter.
        int end = text.length();
        boolean sentenceEnd = false;
        // A new line really ends the sentence, so the model may be told so even without a full stop.
        final boolean newLine = text.charAt(end - 1) == '\n';
        if (newLine) {
            end--;
            sentenceEnd = true;
        }
        final boolean space = end > 0 && text.charAt(end - 1) == ' ';
        if (space) end--;
        while (end > 0 && SENTENCE_END.indexOf(text.charAt(end - 1)) >= 0) {
            end--;
            sentenceEnd = true;
        }
        if (end == 0) return false;
        final char last = text.charAt(end - 1);
        if (!isWordChar(last) && IGNORED.indexOf(last) < 0 && !isNumberSuffix(text, end - 1)) return false;
        if (!sentenceEnd && !space) return false;

        int start = end;
        while (start > 0) {
            char c = text.charAt(start - 1);
            if (c == '\n' || SENTENCE_END.indexOf(c) >= 0 && !isInsideNumber(text, start - 1)) break;
            start--;
        }
        List<Word> words = split(text, start, end);
        // Cut long sentences in big steps, so the model can mostly reuse what it has computed.
        if (words.size() > MAX_WORDS) {
            int half = MAX_WORDS / 2;
            int drop = ((words.size() - MAX_WORDS - 1) / half + 1) * half;
            words = words.subList(drop, words.size());
        }
        final int count = words.size();
        if (count < 2) return false;
        final Word lastWord = words.get(count - 1);
        // Probably an abbreviation like "т." and not the end of a sentence.
        if (sentenceEnd && lastWord.end - lastWord.start == 1 && text.charAt(lastWord.start) != 'я') return false;

        final String[] normalized = new String[count];
        final boolean[] comma = new boolean[count];
        final boolean[] other = new boolean[count];
        for (int i = 0; i < count; i++) {
            Word word = words.get(i);
            normalized[i] = CommaModel.normalize(text.substring(word.start, word.end));
            comma[i] = word.comma;
            other[i] = word.other;
        }
        final float[][] probability = model.predict(normalized, comma, other, sentenceEnd);

        // Gaps that can have got new information: before the last three words
        // (two at the end of a sentence, as the third one was seen already).
        final List<Integer> positions = new ArrayList<>();
        final int newest = probability.length - 1;
        for (int gap = Math.max(1, newest - (CommaModel.LAGS - 1)); gap < count; gap++) {
            Word word = words.get(gap);
            // Older steps are checked too: words from gestures or suggestions don't send a separator,
            // so their step may not have been checked yet. Removed commas stay in memory.
            if (word.comma || word.other
                    || !wantsComma(probability, model.thresholds, gap, shift(mode))) continue;
            final int position = words.get(gap - 1).end;
            final String context = context(normalized, gap);
            final int absolute = cursor < 0 ? position : cursor - (text.length() - position);
            if (remembered(absolute, context)) continue;
            remember(absolute, context);
            positions.add(position);
        }
        if (positions.isEmpty()) return false;

        final int replaceStart = positions.get(0);
        final String original = text.substring(replaceStart);
        final StringBuilder replacement = new StringBuilder(original);
        for (int i = positions.size() - 1; i >= 0; i--) {
            replacement.insert(positions.get(i) - replaceStart, ',');
        }

        connection.deleteTextBeforeCursor(original.length());
        connection.commitText(replacement.toString(), 1);

        return true;
    }

    private static String context(String[] words, int gap) {
        StringBuilder result = new StringBuilder();
        for (int i = Math.max(0, gap - 3); i <= gap; i++) {
            result.append(i == gap ? '|' : ' ').append(words[i]);
        }
        return result.toString();
    }

    /** Text after the cursor position was deleted or a new message was started. */
    private void forget(int cursor) {
        if (cursor < 0) return;
        for (Iterator<Inserted> it = memory.iterator(); it.hasNext(); ) {
            if (it.next().position >= cursor) it.remove();
        }
    }

    private boolean remembered(int position, String context) {
        for (Inserted entry : memory) {
            if (Math.abs(entry.position - position) <= 3 && entry.context.equals(context)) return true;
        }
        return false;
    }

    private void remember(int position, String context) {
        memory.add(new Inserted(position, context));
        if (memory.size() > MAX_MEMORY) memory.remove(0);
    }

    /** A new text field. */
    public void reset() {
        memory.clear();
        clearCache();
    }
}
