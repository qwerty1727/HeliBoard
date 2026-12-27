// SPDX-License-Identifier: GPL-3.0-only
package helium314.keyboard.latin.inputlogic;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Locale;
import java.util.Map;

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

    private final int dw, ds, hidden, mlp;
    final float[] thresholds = new float[LAGS];
    private final Map<String, Integer> words, suffixes3, suffixes4;
    private final float[][] wordVectors, suffix3Vectors, suffix4Vectors;
    private final float[][] gateWeights, stateWeights, mlpWeights, outWeights;
    private final float[] gateBias, stateBias, mlpBias, outBias;

    CommaModel(InputStream stream) throws IOException {
        DataInputStream in = new DataInputStream(stream);
        if (in.readInt() != MAGIC) throw new IOException("not a comma model");
        dw = in.readInt();
        ds = in.readInt();
        hidden = in.readInt();
        mlp = in.readInt();
        if (in.readInt() != LAGS) throw new IOException("unsupported comma model");
        for (int i = 0; i < LAGS; i++) thresholds[i] = in.readFloat();
        words = readVocabulary(in);
        suffixes3 = readVocabulary(in);
        suffixes4 = readVocabulary(in);
        wordVectors = readMatrix(in);
        suffix3Vectors = readMatrix(in);
        suffix4Vectors = readMatrix(in);
        gateWeights = readMatrix(in);
        gateBias = readFloats(in, gateWeights.length);
        stateWeights = readMatrix(in);
        stateBias = readFloats(in, stateWeights.length);
        mlpWeights = readMatrix(in);
        mlpBias = readFloats(in, mlpWeights.length);
        outWeights = readMatrix(in);
        outBias = readFloats(in, outWeights.length);
    }

    private static Map<String, Integer> readVocabulary(DataInputStream in) throws IOException {
        int count = in.readInt();
        byte[] blob = new byte[in.readInt()];
        in.readFully(blob);
        String[] items = new String(blob, StandardCharsets.UTF_8).split("\n", -1);
        if (items.length != count) throw new IOException("broken vocabulary");
        Map<String, Integer> map = new HashMap<>(count * 2);
        for (int i = 0; i < count; i++) map.put(items[i], i);
        return map;
    }

    private static float[] readFloats(DataInputStream in, int count) throws IOException {
        float[] result = new float[count];
        for (int i = 0; i < count; i++) result[i] = in.readFloat();
        return result;
    }

    private static float[][] readMatrix(DataInputStream in) throws IOException {
        int rows = in.readInt();
        int columns = in.readInt();
        float[] scales = readFloats(in, rows);
        float[][] result = new float[rows][columns];
        byte[] row = new byte[columns];
        for (int r = 0; r < rows; r++) {
            in.readFully(row);
            for (int c = 0; c < columns; c++) result[r][c] = row[c] * scales[r];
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
        return cyrillic ? result.toString() : "<lat>";
    }

    private static int lookup(Map<String, Integer> map, String key) {
        Integer id = map.get(key);
        return id == null ? 0 : id;
    }

    private static String suffix(String word, int length) {
        return word.length() <= length ? word : word.substring(word.length() - length);
    }

    private static float dot(float[] a, float[] b) {
        float sum = 0;
        for (int i = 0; i < a.length; i++) sum += a[i] * b[i];
        return sum;
    }

    private static float sigmoid(float x) {
        return (float) (1 / (1 + Math.exp(-x)));
    }

    /**
     * @param sentence    normalized words of the current sentence
     * @param comma       whether there is a comma before each word
     * @param other       whether there is other punctuation before each word
     * @param sentenceEnd whether the sentence is finished
     * @return result[t][lag] is the probability of a comma before word t - lag, seen after word t.
     *         With sentenceEnd there is one more row for the end of the sentence.
     */
    float[][] predict(String[] sentence, boolean[] comma, boolean[] other, boolean sentenceEnd) {
        int steps = sentence.length + (sentenceEnd ? 1 : 0);
        int inputSize = dw + 2 * ds + 3;
        float[][] inputs = new float[steps][inputSize];
        for (int t = 0; t < steps; t++) {
            boolean end = t == sentence.length;
            float[] x = inputs[t];
            int word = end ? 1 : lookup(words, sentence[t]);
            int s3 = end ? 1 : lookup(suffixes3, suffix(sentence[t], 3));
            int s4 = end ? 1 : lookup(suffixes4, suffix(sentence[t], 4));
            System.arraycopy(wordVectors[word], 0, x, 0, dw);
            System.arraycopy(suffix3Vectors[s3], 0, x, dw, ds);
            System.arraycopy(suffix4Vectors[s4], 0, x, dw + ds, ds);
            x[inputSize - 3] = t >= 3 && comma[t - 3] ? 1 : 0;
            x[inputSize - 2] = !end && other[t] ? 1 : 0;
            x[inputSize - 1] = t == 0 ? 1 : 0;
        }

        float[][] result = new float[steps][LAGS];
        float[] state = new float[hidden];
        float[] joined = new float[inputSize + hidden];
        float[] gates = new float[2 * hidden];
        float[] features = new float[hidden + LAGS * inputSize];
        float[] layer = new float[mlp];
        for (int t = 0; t < steps; t++) {
            System.arraycopy(inputs[t], 0, joined, 0, inputSize);
            System.arraycopy(state, 0, joined, inputSize, hidden);
            for (int i = 0; i < 2 * hidden; i++) gates[i] = sigmoid(dot(gateWeights[i], joined) + gateBias[i]);
            for (int i = 0; i < hidden; i++) joined[inputSize + i] = gates[hidden + i] * state[i];
            for (int i = 0; i < hidden; i++) {
                float candidate = (float) Math.tanh(dot(stateWeights[i], joined) + stateBias[i]);
                state[i] += gates[i] * (candidate - state[i]);
            }
            System.arraycopy(state, 0, features, 0, hidden);
            for (int lag = 0; lag < LAGS; lag++) {
                int from = hidden + lag * inputSize;
                if (t >= lag) System.arraycopy(inputs[t - lag], 0, features, from, inputSize);
            }
            for (int i = 0; i < mlp; i++) layer[i] = Math.max(0, dot(mlpWeights[i], features) + mlpBias[i]);
            for (int lag = 0; lag < LAGS; lag++) result[t][lag] = sigmoid(dot(outWeights[lag], layer) + outBias[lag]);
        }
        return result;
    }
}
