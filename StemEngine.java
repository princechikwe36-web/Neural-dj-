package com.neuraldj.app;

import android.content.Context;
import android.util.Base64;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;

import java.io.BufferedOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.util.Arrays;
import java.util.Collections;

/*
 * Real AI stem splitter: Deezer Spleeter 4-stem model (vocals, drums, bass, other) via ONNX Runtime.
 * The app sends the song as 44.1 kHz stereo PCM; this writes vocals.wav and drums.wav
 * (harmonic = bass + other = everything that is left, so the three always add back to the song).
 */
public class StemEngine {
    static final int N = 4096, HOP = 1024, T = 512, F = 1024, BINS = 2049, PAD = N - HOP;
    static final boolean SECOND_PASS = false;
    private static final String[] NAMES = {"vocals", "drums", "bass", "other"};

    private final Context ctx;
    private final File inFile;
    private FileOutputStream pcmOut;
    private long inFrames;
    private volatile int progress = 0;
    private volatile boolean busy = false;

    public StemEngine(Context c) {
        ctx = c;
        inFile = new File(c.getCacheDir(), "stem_in.pcm");
    }

    private static String safe(String k) { return "v5_" + k.replaceAll("[^A-Za-z0-9_-]", "_"); }

    public synchronized boolean begin(long frames) {
        if (busy) return false;
        try {
            if (pcmOut != null) pcmOut.close();
            pcmOut = new FileOutputStream(inFile, false);
            inFrames = frames;
            progress = 0;
            return true;
        } catch (Exception e) { return false; }
    }

    public synchronized boolean pcm(String b64) {
        try { pcmOut.write(Base64.decode(b64, Base64.DEFAULT)); return true; }
        catch (Exception e) { return false; }
    }

    public int progress() { return progress; }

    public File file(String key, String name) {
        return new File(new File(ctx.getCacheDir(), "stems/" + safe(key)), name + ".wav");
    }

    public boolean has(String key) {
        if (key == null || key.startsWith("tmp")) return false;
        return new File(new File(ctx.getCacheDir(), "stems/" + safe(key)), "ok").exists();
    }

    public synchronized boolean start(final String key0) {
        if (busy) return false;
        busy = true;
        progress = 0;
        final String key = safe(key0);
        try { if (pcmOut != null) { pcmOut.close(); pcmOut = null; } } catch (Exception e) { busy = false; return false; }
        new Thread(() -> {
            try {
                android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND); // keep the music smooth while it works
                process(key);
                progress = 1000;
            } catch (Throwable e) {
                android.util.Log.e("StemEngine", "failed", e);
                progress = -1;
            } finally { busy = false; }
        }, "stem-split").start();
        return true;
    }

    // ---------- helpers ----------
    static final class FFT {
        final int n; final float[] cs, sn; final int[] rev;
        FFT(int n) {
            this.n = n; cs = new float[n / 2]; sn = new float[n / 2]; rev = new int[n];
            int bits = Integer.numberOfTrailingZeros(n);
            for (int i = 0; i < n; i++) rev[i] = Integer.reverse(i) >>> (32 - bits);
            for (int i = 0; i < n / 2; i++) { cs[i] = (float) Math.cos(2 * Math.PI * i / n); sn[i] = (float) -Math.sin(2 * Math.PI * i / n); }
        }
        void run(float[] re, float[] im, boolean inv) {
            for (int i = 0; i < n; i++) { int j = rev[i]; if (j > i) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; } }
            for (int len = 2; len <= n; len <<= 1) {
                int h = len >> 1, st = n / len;
                for (int i = 0; i < n; i += len) for (int k = 0; k < h; k++) {
                    float wr = cs[k * st], wi = inv ? -sn[k * st] : sn[k * st];
                    int a = i + k, b = a + h;
                    float tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
                }
            }
            if (inv) for (int i = 0; i < n; i++) { re[i] /= n; im[i] /= n; }
        }
    }

    static final class WavOut {
        final File f; final OutputStream os; long bytes = 0; final byte[] buf = new byte[1 << 16]; int bp = 0;
        WavOut(File f) throws Exception { this.f = f; os = new BufferedOutputStream(new FileOutputStream(f)); os.write(new byte[44]); }
        void put(float l, float r) throws Exception {
            short a = clip(l), b = clip(r);
            buf[bp++] = (byte) a; buf[bp++] = (byte) (a >> 8); buf[bp++] = (byte) b; buf[bp++] = (byte) (b >> 8);
            if (bp >= buf.length) flushBuf();
        }
        static short clip(float v) { int x = Math.round(v * 32767f); return (short) (x > 32767 ? 32767 : x < -32768 ? -32768 : x); }
        void flushBuf() throws Exception { os.write(buf, 0, bp); bytes += bp; bp = 0; }
        void close() throws Exception {
            flushBuf(); os.close();
            RandomAccessFile r = new RandomAccessFile(f, "rw");
            ByteBuffer h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
            h.put("RIFF".getBytes()).putInt((int) (36 + bytes)).put("WAVE".getBytes()).put("fmt ".getBytes())
                    .putInt(16).putShort((short) 1).putShort((short) 2).putInt(44100).putInt(44100 * 4).putShort((short) 4).putShort((short) 16)
                    .put("data".getBytes()).putInt((int) bytes);
            r.seek(0); r.write(h.array()); r.close();
        }
    }

    private File modelFile(String name) throws Exception {
        File dir = new File(ctx.getFilesDir(), "models"); dir.mkdirs();
        File out = new File(dir, name + ".fp16.onnx");
        if (out.exists() && out.length() > 1000000) return out;
        try (InputStream in = ctx.getAssets().open("models/" + name + ".fp16.onnx"); FileOutputStream fo = new FileOutputStream(out)) {
            byte[] b = new byte[1 << 16]; int n;
            while ((n = in.read(b)) > 0) fo.write(b, 0, n);
        }
        return out;
    }

    private void readPcm(RandomAccessFile in, long hdr, long len, long t0, int count, float[] L, float[] R) throws Exception {
        Arrays.fill(L, 0, count, 0f); Arrays.fill(R, 0, count, 0f);
        long a = Math.max(t0, 0), b = Math.min(t0 + count, len);
        if (b <= a) return;
        byte[] raw = new byte[(int) (b - a) * 4];
        in.seek(hdr + a * 4); in.readFully(raw);
        java.nio.ShortBuffer sb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer();
        int off = (int) (a - t0), m = (int) (b - a);
        for (int i = 0; i < m; i++) { L[off + i] = sb.get(2 * i) / 32768f; R[off + i] = sb.get(2 * i + 1) / 32768f; }
    }

    // ---------- the separation ----------
    private void process(String key) throws Exception {
        File dir = new File(ctx.getCacheDir(), "stems/" + key);
        dir.mkdirs();
        new File(dir, "ok").delete();
        final long len = inFrames;
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession[] ss = new OrtSession[4];
        int threads = Math.max(1, Math.min(2, Runtime.getRuntime().availableProcessors() - 2));
        for (int s = 0; s < 4; s++) {
            OrtSession.SessionOptions so = new OrtSession.SessionOptions();
            so.setIntraOpNumThreads(threads);
            try { so.setCPUArenaAllocator(false); } catch (Throwable ignore) {}
            ss[s] = env.createSession(modelFile(NAMES[s]).getAbsolutePath(), so);
            progress = Math.max(progress, s + 1);
        }
        File v1 = new File(dir, "v1.wav");
        // pass 1: split the song into vocals + drums
        if (SECOND_PASS) {
            runPass(env, ss, inFile, 0, len, v1, new File(dir, "drums.wav"), null, 5, 480);
            // pass 2: clean the vocals by running them through the AI again
            runPass(env, ss, v1, 44, len, new File(dir, "vocals.wav"), null, null, 480, 995);
        } else {
            runPass(env, ss, inFile, 0, len, new File(dir, "vocals.wav"), new File(dir, "drums.wav"), null, 5, 995);
        }
        for (OrtSession s : ss) s.close();
        v1.delete();
        new File(dir, "ok").createNewFile();
        // keep only the 4 newest cached songs
        File[] dirs = new File(ctx.getCacheDir(), "stems").listFiles();
        if (dirs != null && dirs.length > 4) {
            Arrays.sort(dirs, (x, y) -> Long.compare(y.lastModified(), x.lastModified()));
            for (int i = 4; i < dirs.length; i++) { File[] fs = dirs[i].listFiles(); if (fs != null) for (File f : fs) f.delete(); dirs[i].delete(); }
        }
    }

    private void runPass(OrtEnvironment env, OrtSession[] ss, File src, long hdr, long len, File outV, File outD, File outH, int p0, int p1) throws Exception {
        RandomAccessFile in = new RandomAccessFile(src, "r");
        int nFrames = (int) Math.ceil((PAD + len) / (double) HOP);
        int segs = (nFrames + T - 1) / T;
        WavOut wV = new WavOut(outV), wD = outD != null ? new WavOut(outD) : null, wH = outH != null ? new WavOut(outH) : null;
        FFT fft = new FFT(N);
        float[] win = new float[N];
        for (int i = 0; i < N; i++) win[i] = (float) (0.5 - 0.5 * Math.cos(2 * Math.PI * i / N));
        int SPAN = T * HOP + N;
        float[] pL = new float[SPAN], pR = new float[SPAN];
        float[][] sre = new float[2][T * BINS], sim = new float[2][T * BINS];
        FloatBuffer inBuf = ByteBuffer.allocateDirect(2 * T * F * 4).order(ByteOrder.nativeOrder()).asFloatBuffer();
        float[][] est = new float[4][2 * T * F];
        float[][] oV = new float[2][SPAN], oD = new float[2][SPAN], oH = new float[2][SPAN];
        float[] ws = new float[SPAN], re = new float[N], im = new float[N], mV = new float[F], mD = new float[F], mH = new float[F];
        long[] shape = {2, 1, T, F};

        for (int sg = 0; sg < segs; sg++) {
            int f0 = sg * T, f1 = Math.min(nFrames, f0 + T), nf = f1 - f0;
            long qStart = (long) f0 * HOP;
            int span = (nf - 1) * HOP + N;
            readPcm(in, hdr, len, qStart - PAD, span, pL, pR);
            for (int c = 0; c < 2; c++) {
                float[] p = c == 0 ? pL : pR;
                for (int fr = 0; fr < T; fr++) {
                    int base = (c * T + fr) * F;
                    if (fr >= nf) { for (int k = 0; k < F; k++) inBuf.put(base + k, 0f); continue; }
                    for (int i = 0; i < N; i++) { re[i] = p[fr * HOP + i] * win[i]; im[i] = 0f; }
                    fft.run(re, im, false);
                    for (int k = 0; k < BINS; k++) { sre[c][fr * BINS + k] = re[k]; sim[c][fr * BINS + k] = im[k]; }
                    for (int k = 0; k < F; k++) inBuf.put(base + k, (float) Math.sqrt(re[k] * re[k] + im[k] * im[k]));
                }
            }
            for (int s = 0; s < 4; s++) {
                inBuf.rewind();
                OnnxTensor t = OnnxTensor.createTensor(env, inBuf, shape);
                OrtSession.Result r = ss[s].run(Collections.singletonMap("x", t));
                FloatBuffer fb = ((OnnxTensor) r.get(0)).getFloatBuffer();
                fb.rewind(); fb.get(est[s]);
                r.close(); t.close();
            }
            for (int fr = 0; fr < nf; fr++) {
                for (int i = 0; i < N; i++) ws[fr * HOP + i] += win[i] * win[i];
                for (int c = 0; c < 2; c++) {
                    int base = (c * T + fr) * F;
                    float sv = 0, sd = 0, sh = 0;
                    for (int k = 0; k < F; k++) {
                        float e0 = est[0][base + k], e1 = est[1][base + k], e2 = est[2][base + k], e3 = est[3][base + k];
                        float d = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3 + 1e-10f;
                        float a0 = (e0 * e0 + 2.5e-11f) / d, a1 = (e1 * e1 + 2.5e-11f) / d, a2 = (e2 * e2 + 2.5e-11f) / d, a3 = (e3 * e3 + 2.5e-11f) / d;
                        // vocal mask a little generous, drums as the AI gives them; vocal + drums never add up to more than the song
                        float pv = (float) Math.sqrt(a0 * Math.sqrt(a0)), pd = a1;
                        if (pv + pd > 1f) pv = 1f - pd;
                        mV[k] = pv; mD[k] = pd;
                        sv += mV[k]; sd += mD[k];
                    }
                    for (int k = 0; k < 6; k++) { sv -= mV[k]; mV[k] = 0f; }
                    synth(fft, win, sre[c], sim[c], fr, mV, sv / F, oV[c], re, im);
                    if (wD != null) synth(fft, win, sre[c], sim[c], fr, mD, sd / F, oD[c], re, im);
                    if (wH != null) synth(fft, win, sre[c], sim[c], fr, mH, sh / F, oH[c], re, im);
                }
            }
            boolean last = sg == segs - 1;
            int emit = last ? span : nf * HOP;
            for (int i = 0; i < emit; i++) {
                long tt = qStart + i - PAD;
                if (tt < 0 || tt >= len) continue;
                float w = ws[i] > 1e-8f ? 1f / ws[i] : 0f;
                wV.put(oV[0][i] * w, oV[1][i] * w);
                if (wD != null) wD.put(oD[0][i] * w, oD[1][i] * w);
                if (wH != null) wH.put(oH[0][i] * w, oH[1][i] * w);
            }
            if (!last) {
                int tail = N - HOP;
                for (int c = 0; c < 2; c++) {
                    System.arraycopy(oV[c], emit, oV[c], 0, tail); Arrays.fill(oV[c], tail, SPAN, 0f);
                    System.arraycopy(oD[c], emit, oD[c], 0, tail); Arrays.fill(oD[c], tail, SPAN, 0f);
                    System.arraycopy(oH[c], emit, oH[c], 0, tail); Arrays.fill(oH[c], tail, SPAN, 0f);
                }
                System.arraycopy(ws, emit, ws, 0, tail); Arrays.fill(ws, tail, SPAN, 0f);
            }
            progress = p0 + (int) ((p1 - p0) * (long) (sg + 1) / segs);
        }
        wV.close(); if (wD != null) wD.close(); if (wH != null) wH.close(); in.close();
    }

    private void synth(FFT fft, float[] win, float[] sre, float[] sim, int fr, float[] mask, float avg, float[] out, float[] re, float[] im) {
        for (int k = 0; k < BINS; k++) {
            float m = k < F ? mask[k] : avg;
            re[k] = sre[fr * BINS + k] * m; im[k] = sim[fr * BINS + k] * m;
        }
        for (int k = 1; k < N / 2; k++) { re[N - k] = re[k]; im[N - k] = -im[k]; }
        fft.run(re, im, true);
        int o = fr * HOP;
        for (int i = 0; i < N; i++) out[o + i] += re[i] * win[i];
    }
}
