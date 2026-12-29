// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin.inputlogic;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.regex.Pattern;

/**
 * A small neural network (GRU) that predicts where Russian text needs commas.
 * Runs fully on the device; no Android dependencies.
 * <p>
 * Trained on UD_Russian-Taiga and UD_Russian-GSD (CC BY-SA 4.0) and public domain
 * Russian literature, plus generated sentences with profanity and chat phrases.
 * The weights are in assets/ru_commas.bin.
 */
final class CommaModel {
    /** A comma before word t can be predicted after words t, t+1 and t+2. */
    static final int LAGS = 3;

    private static final int MAGIC = 0x52434D31;
    /** Bound individual matrices so malformed model files cannot request huge allocations. */
    private static final long MAX_MATRIX_FLOATS = 8_000_000L;
    private static final int MAX_VOCAB_ENTRIES = 100_000;
    private static final int MAX_VOCAB_BYTES = 2_000_000;
    /** Bound the total decoded matrix payload as well as each individual matrix. */
    private static final long MAX_TOTAL_MATRIX_FLOATS = 6_000_000L;
    private long matrixFloatsRead;
    /** "ахаха", "хпхпх", "хехе"... are one word for the model. Must match the training script. */
    private static final Pattern LAUGHTER =
            Pattern.compile("(?=(?:[^х]*х){2})[ахпыэ]{4,}|(?:хи){2,}х?|(?:хе){2,}х?");

    private final int dw, ds, hidden, mlp;
    final float[] thresholds = new float[LAGS];
    private final Map<String, Integer> words, suffixes3, suffixes4;
    private final float[][] wordVectors, suffix3Vectors, suffix4Vectors;
    private final float[][] gateWeights, stateWeights, mlpWeights, outWeights;
    private final float[] gateBias, stateBias, mlpBias, outBias;

    CommaModel(InputStream stream) throws IOException {
        DataInputStream in = new DataInputStream(stream);
        if (in.readInt() != MAGIC) throw new IOException("not a comma model");
        // sizes are checked before anything is allocated, so a damaged file can't exhaust the memory
        dw = readSize(in, 1024);
        ds = readSize(in, 1024);
        hidden = readSize(in, 1024);
        mlp = readSize(in, 1024);
        if (in.readInt() != LAGS) throw new IOException("unsupported comma model");
        for (int i = 0; i < LAGS; i++) {
            thresholds[i] = in.readFloat();
            if (!Float.isFinite(thresholds[i]) || thresholds[i] <= 0f || thresholds[i] >= 1f)
                throw new IOException("broken comma model: invalid threshold");
        }
        words = readVocabulary(in);
        suffixes3 = readVocabulary(in);
        suffixes4 = readVocabulary(in);
        final int input = dw + 2 * ds + 3;
        wordVectors = readMatrix(in, words.size(), dw);
        suffix3Vectors = readMatrix(in, suffixes3.size(), ds);
        suffix4Vectors = readMatrix(in, suffixes4.size(), ds);
        gateWeights = readMatrix(in, 2 * hidden, input + hidden);
        gateBias = readFloats(in, gateWeights.length);
        stateWeights = readMatrix(in, hidden, input + hidden);
        stateBias = readFloats(in, stateWeights.length);
        mlpWeights = readMatrix(in, mlp, hidden + LAGS * input);
        mlpBias = readFloats(in, mlpWeights.length);
        outWeights = readMatrix(in, LAGS, mlp);
        outBias = readFloats(in, outWeights.length);
        if (in.read() != -1) throw new IOException("broken comma model: trailing data");
    }

    private static Map<String, Integer> readVocabulary(DataInputStream in) throws IOException {
        int count = readSize(in, MAX_VOCAB_ENTRIES);
        byte[] blob = new byte[readSize(in, MAX_VOCAB_BYTES)];
        in.readFully(blob);
        final String decoded;
        try {
            decoded = StandardCharsets.UTF_8.newDecoder()
                    .onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT)
                    .decode(ByteBuffer.wrap(blob)).toString();
        } catch (CharacterCodingException e) {
            throw new IOException("broken vocabulary: invalid UTF-8", e);
        }
        String[] items = decoded.split("\\n", -1);
        if (items.length != count) throw new IOException("broken vocabulary");
        Map<String, Integer> map = new HashMap<>(count * 2);
        for (int i = 0; i < count; i++) {
            if (items[i].isEmpty() || map.put(items[i], i) != null)
                throw new IOException("broken vocabulary: empty or duplicate entry");
        }
        return map;
    }

    private static float[] readFloats(DataInputStream in, int count) throws IOException {
        float[] result = new float[count];
        for (int i = 0; i < count; i++) {
            result[i] = in.readFloat();
            if (!Float.isFinite(result[i])) throw new IOException("broken comma model: non-finite value");
        }
        return result;
    }

    private static int readSize(DataInputStream in, int max) throws IOException {
        final int size = in.readInt();
        if (size <= 0 || size > max) throw new IOException("broken comma model: size " + size);
        return size;
    }

    private float[][] readMatrix(DataInputStream in, int rows, int columns) throws IOException {
        if (in.readInt() != rows || in.readInt() != columns)
            throw new IOException("broken comma model: unexpected matrix shape");
        long matrixFloats = (long) rows * columns;
        if (matrixFloats > MAX_MATRIX_FLOATS || matrixFloatsRead + matrixFloats > MAX_TOTAL_MATRIX_FLOATS)
            throw new IOException("broken comma model: matrix allocation limit exceeded");
        matrixFloatsRead += matrixFloats;
        float[] scales = readFloats(in, rows);
        for (float scale : scales) {
            if (scale <= 0f) throw new IOException("broken comma model: invalid matrix scale");
        }
        float[][] result = new float[rows][columns];
        byte[] row = new byte[columns];
        for (int r = 0; r < rows; r++) {
            in.readFully(row);
            for (int c = 0; c < columns; c++) {
                result[r][c] = row[c] * scales[r];
                if (!Float.isFinite(result[r][c]))
                    throw new IOException("broken comma model: non-finite matrix value");
            }
        }
        return result;
    }

    /** The same normalization as used for training. */
    static String normalize(String word) {
        String lower = word.toLowerCase(Locale.ROOT).replace('ё', 'е');
        boolean cyrillic = false;
        StringBuilder result = new StringBuilder(lower.length());
        for (int i = 0; i < lower.length(); i++) {
            char c = lower.charAt(i);
            if (Character.isDigit(c)) return "<num>";
            if (c >= 'а' && c <= 'я') cyrillic = true;
            if (c != '\u0300' && c != '\u0301') result.append(c);
        }
        if (!cyrillic) return "<lat>";
        final String normalized = result.toString();
        return LAUGHTER.matcher(normalized.replace("-", "")).matches() ? "хаха" : normalized;
    }

    private static int lookup(Map<String, Integer> map, String key) {
        Integer id = map.get(key);
        return id == null ? 0 : id;
    }

    private static String suffix(String word, int length) {
        return word.length() <= length ? word : word.substring(word.length() - length);
    }

    private static float dot(float[] a, float[] b) {
        // four independent sums let the CPU overlap the additions, several times faster
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        final int n = a.length;
        int i = 0;
        for (; i + 3 < n; i += 4) {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
        }
        for (; i < n; i++) s0 += a[i] * b[i];
        return s0 + s1 + s2 + s3;
    }

    private static float sigmoid(float x) {
        return (float) (1 / (1 + Math.exp(-x)));
    }

    /** A word which was already processed: what went in and the state of the network after it. */
    private static final class Step {
        final String word;
        final boolean comma;
        final boolean other;
        final float[] input;
        final float[] state;

        Step(String word, boolean comma, boolean other, float[] input, float[] state) {
            this.word = word;
            this.comma = comma;
            this.other = other;
            this.input = input;
            this.state = state;
        }
    }

    /** The sentence typed so far, so that usually only the new word has to be computed. */
    private final List<Step> cache = new ArrayList<>();

    /** Clear recurrent state between independent evaluation examples. */
    void reset() {
        cache.clear();
    }

    /**
     * Not thread safe.
     *
     * @param sentence    normalized words of the current sentence
     * @param comma       whether there is a comma before each word
     * @param other       whether there is other punctuation before each word
     * @param sentenceEnd whether the sentence is finished
     * @return result[t][lag] is the probability of a comma before word t - lag, seen after word t.
     *         With sentenceEnd there is one more row for the end of the sentence.
     *         Only the last {@link #LAGS} rows are filled.
     */
    float[][] predict(String[] sentence, boolean[] comma, boolean[] other, boolean sentenceEnd) {
        int known = 0;
        while (known < sentence.length && known < cache.size()) {
            Step step = cache.get(known);
            if (!step.word.equals(sentence[known]) || step.comma != (known >= 3 && comma[known - 3])
                    || step.other != other[known]) break;
            known++;
        }
        cache.subList(known, cache.size()).clear();
        for (int t = known; t < sentence.length; t++) {
            boolean before = t >= 3 && comma[t - 3];
            float[] x = input(sentence[t], before, other[t], t == 0);
            float[] state = advance(x, t == 0 ? new float[hidden] : cache.get(t - 1).state);
            cache.add(new Step(sentence[t], before, other[t], x, state));
        }

        List<float[]> inputs = new ArrayList<>(sentence.length + 1);
        List<float[]> states = new ArrayList<>(sentence.length + 1);
        for (Step step : cache) {
            inputs.add(step.input);
            states.add(step.state);
        }
        if (sentenceEnd) {
            int t = sentence.length;
            float[] x = input(null, t >= 3 && comma[t - 3], false, t == 0);
            inputs.add(x);
            states.add(advance(x, t == 0 ? new float[hidden] : states.get(t - 1)));
        }

        float[][] result = new float[inputs.size()][LAGS];
        int inputSize = dw + 2 * ds + 3;
        float[] features = new float[hidden + LAGS * inputSize];
        float[] layer = new float[mlp];
        for (int t = Math.max(0, inputs.size() - LAGS); t < inputs.size(); t++) {
            Arrays.fill(features, 0);
            System.arraycopy(states.get(t), 0, features, 0, hidden);
            for (int lag = 0; lag < LAGS && lag <= t; lag++) {
                System.arraycopy(inputs.get(t - lag), 0, features, hidden + lag * inputSize, inputSize);
            }
            for (int i = 0; i < mlp; i++) layer[i] = Math.max(0, dot(mlpWeights[i], features) + mlpBias[i]);
            for (int lag = 0; lag < LAGS; lag++) result[t][lag] = sigmoid(dot(outWeights[lag], layer) + outBias[lag]);
        }
        return result;
    }

    /** @param word the normalized word, or null for the end of the sentence */
    private float[] input(String word, boolean commaThreeBack, boolean other, boolean first) {
        int inputSize = dw + 2 * ds + 3;
        float[] x = new float[inputSize];
        System.arraycopy(wordVectors[word == null ? 1 : lookup(words, word)], 0, x, 0, dw);
        System.arraycopy(suffix3Vectors[word == null ? 1 : lookup(suffixes3, suffix(word, 3))], 0, x, dw, ds);
        System.arraycopy(suffix4Vectors[word == null ? 1 : lookup(suffixes4, suffix(word, 4))], 0, x, dw + ds, ds);
        x[inputSize - 3] = commaThreeBack ? 1 : 0;
        x[inputSize - 2] = other ? 1 : 0;
        x[inputSize - 1] = first ? 1 : 0;
        return x;
    }

    /** One step of the recurrent layer, returns the new state. */
    private float[] advance(float[] x, float[] state) {
        float[] joined = Arrays.copyOf(x, x.length + hidden);
        System.arraycopy(state, 0, joined, x.length, hidden);
        float[] gates = new float[2 * hidden];
        for (int i = 0; i < 2 * hidden; i++) gates[i] = sigmoid(dot(gateWeights[i], joined) + gateBias[i]);
        for (int i = 0; i < hidden; i++) joined[x.length + i] = gates[hidden + i] * state[i];
        float[] next = new float[hidden];
        for (int i = 0; i < hidden; i++) {
            float candidate = (float) Math.tanh(dot(stateWeights[i], joined) + stateBias[i]);
            next[i] = state[i] + gates[i] * (candidate - state[i]);
        }
        return next;
    }
}
