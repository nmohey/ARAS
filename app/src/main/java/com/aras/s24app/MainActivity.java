package com.aras.s24app;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.media.MediaMetadataRetriever;
import android.net.Uri;
import android.os.AsyncTask;
import android.os.Bundle;
import android.os.Environment;
import android.widget.Button;
import android.widget.ProgressBar;
import android.widget.TextView;
import android.widget.Toast;
import android.view.View;
import androidx.appcompat.app.AppCompatActivity;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.File;
import java.io.FileWriter;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.io.IOException;
import java.io.InputStream;
import java.io.FileOutputStream;

public class MainActivity extends AppCompatActivity {

    // ── Model names & files ──────────────────────────
    private static final String[] YOLO_MODEL_NAMES = {
            "YOLOv8n", "YOLO11n", "YOLO26n"
    };
    private static final String[] YOLO_MODEL_FILES = {
            "yolov8n_float32.tflite",
            "yolo11n_float32.tflite",
            "yolo26n_float32.tflite"
    };
    private static final String[] DFINE_MODEL_NAMES = {
            "D-FINE-N", "D-FINE-S"
    };
    private static final String[] DFINE_MODEL_FILES = {
            "dfine_n_coco.onnx",
            "dfine_s_coco.onnx"
    };

    private static final int PICK_VIDEO_REQUEST = 1001;
    private static final int FRAMES_LIMIT       = 30;

    // ── UI ───────────────────────────────────────────
    private Button      btnModelV8, btnModelV11,
            btnModelV26, btnModelDFineN,
            btnModelDFineS;
    private Button      btnPickVideo, btnRun, btnSave;
    private Button      btnRuns1, btnRuns3, btnRuns5;
    private Button btnReset;
    private TextView    tvCurrentModel, tvSelectedVideo,
            tvCurrentRuns, tvStatus,
            tvResults;
    private ProgressBar progressBar;

    // ── State ────────────────────────────────────────
    private int     selectedModelIndex = 4; // D-FINE-S
    private boolean isYoloModel        = false;
    private int     selectedRuns       = 3;
    private Uri     selectedVideoUri   = null;

    private YoloDetector  yoloDetector  = null;
    private DFineDetector dfineDetector = null;

    private StringBuilder allResultsText =
            new StringBuilder();
    private JSONArray     allResultsJson =
            new JSONArray();
    private boolean       hasResults     = false;

    // ── On-Device VLM Section ────────────────────────
    private Button      btnVlmFastVLM, btnVlmE2B,
            btnVlmE4B;
    private Button      btnVlmLoadModel, btnVlmPickVideo,
            btnVlmRun, btnVlmOnDeviceSave,
            btnVlmOnDeviceReset;
    private ProgressBar vlmOnDeviceProgressBar;
    private TextView    tvVlmCurrentModel, tvVlmModelStatus,
            tvVlmSelectedVideo,
            tvVlmOnDeviceStatus,
            tvVlmOnDeviceResults;

    private static final String[] VLM_NAMES = {
            "FastVLM-0.5B", "Gemma 4 E2B", "Gemma 4 E4B"
    };
    private int     selectedVlmIndex  = 2; // E4B default
    private Uri     vlmModelUri       = null;
    private Uri     vlmVideoUri       = null;
    private String  vlmModelPath      = null;

    private static final int PICK_VLM_MODEL_REQUEST = 2001;
    private static final int PICK_VLM_VIDEO_REQUEST = 2002;
    private static final int VLM_FRAMES_LIMIT       = 10;

    private StringBuilder vlmResultsText = new StringBuilder();
    private boolean       hasVlmResults  = false;
    private ProgressBar vlmDownloadProgressBar;
    private TextView    tvVlmDownloadProgress;
    private Button      btnVlmDownload;

    // ── Lifecycle ────────────────────────────────────
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);
        bindViews();
        setupListeners();
        updateModelButtons();
        updateRunsButtons();
    }

    private void bindViews() {
        btnModelV8     = findViewById(R.id.btnModelV8);
        btnModelV11    = findViewById(R.id.btnModelV11);
        btnModelV26    = findViewById(R.id.btnModelV26);
        btnModelDFineN = findViewById(R.id.btnModelDFineN);
        btnModelDFineS = findViewById(R.id.btnModelDFineS);
        btnPickVideo   = findViewById(R.id.btnPickVideo);
        btnRun         = findViewById(R.id.btnRun);
        btnSave        = findViewById(R.id.btnSave);
        btnReset = findViewById(R.id.btnReset);
        btnRuns1       = findViewById(R.id.btnRuns1);
        btnRuns3       = findViewById(R.id.btnRuns3);
        btnRuns5       = findViewById(R.id.btnRuns5);
        tvCurrentModel = findViewById(R.id.tvCurrentModel);
        tvSelectedVideo= findViewById(R.id.tvSelectedVideo);
        tvCurrentRuns  = findViewById(R.id.tvCurrentRuns);
        tvStatus       = findViewById(R.id.tvStatus);
        tvResults      = findViewById(R.id.tvResults);
        progressBar    = findViewById(R.id.progressBar);
        // ── On-Device VLM ──
        btnVlmFastVLM          = findViewById(R.id.btnVlmFastVLM);
        btnVlmE2B              = findViewById(R.id.btnVlmE2B);
        btnVlmE4B              = findViewById(R.id.btnVlmE4B);
        btnVlmLoadModel        = findViewById(R.id.btnVlmLoadModel);
        btnVlmPickVideo        = findViewById(R.id.btnVlmPickVideo);
        btnVlmRun              = findViewById(R.id.btnVlmRun);
        btnVlmOnDeviceSave     = findViewById(R.id.btnVlmOnDeviceSave);
        btnVlmOnDeviceReset    = findViewById(R.id.btnVlmOnDeviceReset);
        vlmOnDeviceProgressBar = findViewById(R.id.vlmOnDeviceProgressBar);
        tvVlmCurrentModel      = findViewById(R.id.tvVlmCurrentModel);
        tvVlmModelStatus       = findViewById(R.id.tvVlmModelStatus);
        tvVlmSelectedVideo     = findViewById(R.id.tvVlmSelectedVideo);
        tvVlmOnDeviceStatus    = findViewById(R.id.tvVlmOnDeviceStatus);
        tvVlmOnDeviceResults   = findViewById(R.id.tvVlmOnDeviceResults);
        vlmDownloadProgressBar = findViewById(R.id.vlmDownloadProgressBar);
        tvVlmDownloadProgress  = findViewById(R.id.tvVlmDownloadProgress);
        btnVlmDownload         = findViewById(R.id.btnVlmDownload);
    }

    private void setupListeners() {
        // Model selection
        btnModelV8.setOnClickListener(
                v -> selectModel(0, true));
        btnModelV11.setOnClickListener(
                v -> selectModel(1, true));
        btnModelV26.setOnClickListener(
                v -> selectModel(2, true));
        btnModelDFineN.setOnClickListener(
                v -> selectModel(3, false));
        btnModelDFineS.setOnClickListener(
                v -> selectModel(4, false));

        // Runs selection
        btnRuns1.setOnClickListener(v -> selectRuns(1));
        btnRuns3.setOnClickListener(v -> selectRuns(3));
        btnRuns5.setOnClickListener(v -> selectRuns(5));

        // Pick video
        btnPickVideo.setOnClickListener(v -> {
            Intent intent = new Intent(
                    Intent.ACTION_PICK);
            intent.setType("video/*");
            startActivityForResult(
                    intent, PICK_VIDEO_REQUEST);
        });

        // Run
        btnRun.setOnClickListener(v -> {
            if (selectedVideoUri == null) {
                Toast.makeText(this,
                        "Please pick a video first",
                        Toast.LENGTH_SHORT).show();
                return;
            }
            loadModelAndRun();
        });

        // Save
        btnSave.setOnClickListener(
                v -> saveResults());

        btnReset.setOnClickListener(v -> {
            allResultsText = new StringBuilder();
            allResultsJson  = new JSONArray();
            hasResults      = false;
            tvResults.setText("");
            btnSave.setVisibility(View.GONE);
            btnReset.setVisibility(View.GONE);
            tvStatus.setText("Select a model and video to begin");
        });

        // ── On-Device VLM listeners ──
        btnVlmFastVLM.setOnClickListener(v -> selectVlm(0));
        btnVlmE2B.setOnClickListener(v -> selectVlm(1));
        btnVlmE4B.setOnClickListener(v -> selectVlm(2));

        btnVlmLoadModel.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.setType("*/*");
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            startActivityForResult(intent, PICK_VLM_MODEL_REQUEST);
        });

        btnVlmPickVideo.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_PICK);
            intent.setType("video/*");
            startActivityForResult(intent, PICK_VLM_VIDEO_REQUEST);
        });

        btnVlmRun.setOnClickListener(v -> {
            if (vlmModelPath == null) {
                Toast.makeText(this,
                        "Please pick a .litertlm model file first",
                        Toast.LENGTH_SHORT).show();
                return;
            }
            if (vlmVideoUri == null) {
                Toast.makeText(this,
                        "Please pick a video first",
                        Toast.LENGTH_SHORT).show();
                return;
            }
            runVlmDetection();
        });

        btnVlmOnDeviceSave.setOnClickListener(
                v -> saveVlmResults());

        btnVlmOnDeviceReset.setOnClickListener(v -> {
            vlmResultsText = new StringBuilder();
            hasVlmResults  = false;
            tvVlmOnDeviceResults.setText("");
            btnVlmOnDeviceSave.setVisibility(View.GONE);
            btnVlmOnDeviceReset.setVisibility(View.GONE);
            tvVlmOnDeviceStatus.setText(
                    "Select a VLM model file and video to begin");
        });
        btnVlmDownload.setOnClickListener(v -> downloadVlmModel());

        updateVlmButtons();
    }

    @Override
    protected void onActivityResult(int requestCode,
                                    int resultCode, Intent data) {
        super.onActivityResult(
                requestCode, resultCode, data);
        if (requestCode == PICK_VIDEO_REQUEST
                && resultCode == Activity.RESULT_OK
                && data != null) {
            selectedVideoUri = data.getData();
            String name = selectedVideoUri
                    .getLastPathSegment();
            tvSelectedVideo.setText(
                    "Selected: " + name);
        } else if (requestCode == PICK_VLM_MODEL_REQUEST
        && resultCode == Activity.RESULT_OK
        && data != null) {
        vlmModelUri = data.getData();
        // Copy to cache so LiteRT-LM can access it
        tvVlmModelStatus.setText("Loading model path...");
        new Thread(() -> {
            try {
                File f = copyUriToCache(
                        vlmModelUri,
                        VLM_NAMES[selectedVlmIndex]
                                .replace(" ", "_")
                                + ".litertlm");
                vlmModelPath = f.getAbsolutePath();
                runOnUiThread(() ->
                        tvVlmModelStatus.setText(
                                "Model ready: "
                                        + VLM_NAMES[selectedVlmIndex]));
            } catch (Exception e) {
                runOnUiThread(() ->
                        tvVlmModelStatus.setText(
                                "Error: " + e.getMessage()));
            }
        }).start();

    } else if (requestCode == PICK_VLM_VIDEO_REQUEST
        && resultCode == Activity.RESULT_OK
        && data != null) {
        vlmVideoUri = data.getData();
        tvVlmSelectedVideo.setText("Selected: "
                + vlmVideoUri.getLastPathSegment());
    }
    }

    // ── Model & runs selection ───────────────────────

    private void selectModel(int index,
                             boolean isYolo) {
        selectedModelIndex = index;
        isYoloModel        = isYolo;
        // Close existing detector
        closeDetectors();
        updateModelButtons();
    }

    private void selectRuns(int runs) {
        selectedRuns = runs;
        updateRunsButtons();
    }

    private void updateModelButtons() {
        int ic = 0xFF16213e, ac = 0xFF0f3460;
        int it = 0xFFaaaaaa, at = 0xFF4fc3f7;
        setBtn(btnModelV8,
                selectedModelIndex == 0, ac, ic, at, it);
        setBtn(btnModelV11,
                selectedModelIndex == 1, ac, ic, at, it);
        setBtn(btnModelV26,
                selectedModelIndex == 2, ac, ic, at, it);
        setBtn(btnModelDFineN,
                selectedModelIndex == 3, ac, ic, at, it);
        setBtn(btnModelDFineS,
                selectedModelIndex == 4, ac, ic, at, it);

        String name = selectedModelIndex < 3
                ? YOLO_MODEL_NAMES[selectedModelIndex]
                : DFINE_MODEL_NAMES[
                selectedModelIndex - 3];
        tvCurrentModel.setText(
                "Active model: " + name);
    }

    private void updateRunsButtons() {
        int ic = 0xFF16213e, ac = 0xFF0f3460;
        int it = 0xFFaaaaaa, at = 0xFF4fc3f7;
        setBtn(btnRuns1,
                selectedRuns == 1, ac, ic, at, it);
        setBtn(btnRuns3,
                selectedRuns == 3, ac, ic, at, it);
        setBtn(btnRuns5,
                selectedRuns == 5, ac, ic, at, it);
        tvCurrentRuns.setText(
                "Runs: " + selectedRuns);
    }

    private void setBtn(Button b, boolean active,
                        int ac, int ic, int at, int it) {
        b.setBackgroundTintList(
                android.content.res.ColorStateList
                        .valueOf(active ? ac : ic));
        b.setTextColor(active ? at : it);
    }

    // ── Load model & run ─────────────────────────────

    private void loadModelAndRun() {
        setRunningState(true);
        tvStatus.setText("Loading model...");

        new AsyncTask<Void, String, String>() {

            @Override
            protected String doInBackground(
                    Void... v) {
                try {
                    // Load detector
                    if (isYoloModel) {
                        if (yoloDetector == null
                                || !yoloDetector
                                .getModelName()
                                .equals(YOLO_MODEL_NAMES[
                                        selectedModelIndex])) {
                            closeDetectors();
                            yoloDetector =
                                    new YoloDetector(
                                            MainActivity.this,
                                            YOLO_MODEL_FILES[
                                                    selectedModelIndex],
                                            YOLO_MODEL_NAMES[
                                                    selectedModelIndex]);
                        }
                    } else {
                        int di =
                                selectedModelIndex - 3;
                        if (dfineDetector == null
                                || !dfineDetector
                                .getModelName()
                                .equals(
                                        DFINE_MODEL_NAMES[di])) {
                            closeDetectors();
                            dfineDetector =
                                    new DFineDetector(
                                            MainActivity.this,
                                            DFINE_MODEL_FILES[di],
                                            DFINE_MODEL_NAMES[di]);
                        }
                    }
                    publishProgress(
                            "Model loaded. Extracting frames...");
                    return runDetection();
                } catch (Exception e) {
                    return "ERROR: " + e.getMessage();
                }
            }

            @Override
            protected void onProgressUpdate(
                    String... v) {
                tvStatus.setText(v[0]);
            }

            @Override
            protected void onPostExecute(
                    String result) {
                setRunningState(false);
                allResultsText.append(result)
                        .append("\n");
                tvResults.setText(
                        allResultsText.toString());
                hasResults = true;
                btnSave.setVisibility(View.VISIBLE);
                btnReset.setVisibility(View.VISIBLE);
                tvStatus.setText("✅ Done!");
            }

            private String runDetection()
                    throws Exception {
                StringBuilder sb =
                        new StringBuilder();

                String modelName = isYoloModel
                        ? YOLO_MODEL_NAMES[
                        selectedModelIndex]
                        : DFINE_MODEL_NAMES[
                        selectedModelIndex - 3];

                String videoName =
                        selectedVideoUri
                                .getLastPathSegment();

                sb.append("=== ")
                        .append(modelName)
                        .append(" | ")
                        .append(videoName)
                        .append(" ===\n");

                // Extract frames
                List<Bitmap> frames =
                        extractFrames(
                                selectedVideoUri,
                                FRAMES_LIMIT);
                publishProgress("Extracted "
                        + frames.size()
                        + " frames. Running "
                        + selectedRuns + " run(s)...");

                JSONObject videoResult =
                        new JSONObject();
                videoResult.put("model", modelName);
                videoResult.put("video", videoName);
                JSONArray runsArr = new JSONArray();

                List<Double> overallAvgs =
                        new ArrayList<>();

                for (int run = 1;
                     run <= selectedRuns; run++) {
                    List<Long> lats =
                            new ArrayList<>();
                    JSONArray framesArr =
                            new JSONArray();

                    for (int i = 0;
                         i < frames.size(); i++) {
                        Bitmap frame = frames.get(i);
                        long start =
                                System.currentTimeMillis();

                        List<?> dets;
                        if (isYoloModel) {
                            dets = yoloDetector
                                    .detect(frame);
                        } else {
                            dets = dfineDetector
                                    .detect(frame);
                        }

                        long lat =
                                System.currentTimeMillis()
                                        - start;
                        lats.add(lat);

                        // Build detection string
                        StringBuilder ds =
                                new StringBuilder();
                        for (Object d : dets) {
                            if (ds.length() > 0)
                                ds.append(", ");
                            if (isYoloModel) {
                                YoloDetector.Detection
                                        yd =
                                        (YoloDetector
                                                .Detection) d;
                                ds.append(yd.label)
                                        .append("(")
                                        .append(String.format(
                                                "%.2f",
                                                yd.confidence))
                                        .append(")");
                            } else {
                                DFineDetector.Detection
                                        dd =
                                        (DFineDetector
                                                .Detection) d;
                                ds.append(dd.label)
                                        .append("(")
                                        .append(String.format(
                                                "%.2f",
                                                dd.confidence))
                                        .append(")");
                            }
                        }

                        String line =
                                String.format(
                                        "  Run %d | Frame %2d"
                                                + " | %4dms"
                                                + " | %d obj | %s",
                                        run, i + 1, lat,
                                        dets.size(),
                                        ds.length() > 0
                                                ? ds.toString()
                                                : "none");
                        publishProgress(line);
                        sb.append(line).append("\n");

                        JSONObject fo =
                                new JSONObject();
                        fo.put("run",    run);
                        fo.put("frame",  i + 1);
                        fo.put("lat_ms", lat);
                        fo.put("n_dets", dets.size());
                        fo.put("dets",
                                ds.toString());
                        framesArr.put(fo);
                    }

                    // Run summary
                    double avg = mean(lats);
                    double std = std(lats);
                    double fps = avg > 0
                            ? 1000.0 / avg : 0;
                    overallAvgs.add(avg);

                    String runSum = String.format(
                            "  Run %d: Avg=%.1fms"
                                    + " StdDev=%.1fms"
                                    + " FPS=%.2f",
                            run, avg, std, fps);
                    sb.append(runSum).append("\n");
                    publishProgress(runSum);

                    JSONObject ro = new JSONObject();
                    ro.put("run",      run);
                    ro.put("avg_ms",
                            Math.round(avg*10)/10.0);
                    ro.put("std_ms",
                            Math.round(std*10)/10.0);
                    ro.put("fps",
                            Math.round(fps*100)/100.0);
                    ro.put("frames",   framesArr);
                    runsArr.put(ro);
                }

                // Overall summary
                double overallAvg =
                        meanD(overallAvgs);
                double overallFps = overallAvg > 0
                        ? 1000.0 / overallAvg : 0;
                String overall = String.format(
                        "OVERALL %s | %s:"
                                + " Avg=%.1fms FPS=%.2f\n",
                        modelName, videoName,
                        overallAvg, overallFps);
                sb.append(overall);
                publishProgress(overall.trim());

                videoResult.put("runs",   runsArr);
                videoResult.put(
                        "overall_avg_ms",
                        Math.round(overallAvg*10)/10.0);
                videoResult.put(
                        "overall_fps",
                        Math.round(overallFps*100)/100.0);
                allResultsJson.put(videoResult);

                for (Bitmap b : frames) b.recycle();
                return sb.toString();
            }
        }.execute();
    }

    // ── Frame extraction ─────────────────────────────

    private List<Bitmap> extractFrames(
            Uri videoUri, int maxFrames)
            throws Exception {
        MediaMetadataRetriever mmr =
                new MediaMetadataRetriever();
        mmr.setDataSource(this, videoUri);
        String durStr = mmr.extractMetadata(
                MediaMetadataRetriever
                        .METADATA_KEY_DURATION);
        long durMs = Long.parseLong(durStr);
        int nFrames = Math.min(maxFrames,
                (int)(durMs / 1000));
        List<Bitmap> frames = new ArrayList<>();
        for (int i = 0; i < nFrames; i++) {
            long timeUs = i * 1000L * 1000L;
            Bitmap b = mmr.getFrameAtTime(
                    timeUs,
                    MediaMetadataRetriever
                            .OPTION_CLOSEST);
            if (b != null) frames.add(b);
        }
        mmr.release();
        return frames;
    }

    // ── Stats helpers ────────────────────────────────

    private double mean(List<Long> vals) {
        if (vals.isEmpty()) return 0;
        long sum = 0;
        for (long v : vals) sum += v;
        return (double) sum / vals.size();
    }

    private double meanD(List<Double> vals) {
        if (vals.isEmpty()) return 0;
        double sum = 0;
        for (double v : vals) sum += v;
        return sum / vals.size();
    }

    private double std(List<Long> vals) {
        if (vals.size() < 2) return 0;
        double avg = mean(vals);
        double var = 0;
        for (long v : vals)
            var += (v - avg) * (v - avg);
        return Math.sqrt(var / vals.size());
    }

    // ── Save results ─────────────────────────────────

    private void saveResults() {
        if (!hasResults) return;
        try {
            String modelName =
                    selectedModelIndex < 3
                            ? YOLO_MODEL_NAMES[
                            selectedModelIndex]
                            : DFINE_MODEL_NAMES[
                            selectedModelIndex - 3];
            String mn = modelName.toLowerCase()
                    .replace("-", "")
                    .replace(".", "");
            String ts = new SimpleDateFormat(
                    "yyyyMMdd_HHmmss", Locale.US)
                    .format(new Date());
            String base = "aras_s24_"
                    + mn + "_" + ts;

            File dl = Environment
                    .getExternalStoragePublicDirectory(
                            Environment.DIRECTORY_DOWNLOADS);

            // TXT
            File txt = new File(dl, base + ".txt");
            FileWriter fw = new FileWriter(txt);
            fw.write("ARAS — S24 Ultra"
                    + " Detection Experiment\n");
            fw.write("Model: " + modelName + "\n");
            fw.write("Device: Samsung S24 Ultra\n");
            fw.write("Date: " + new Date() + "\n\n");
            fw.write(allResultsText.toString());
            fw.close();

            // JSON
            File json =
                    new File(dl, base + ".json");
            FileWriter jw = new FileWriter(json);
            JSONObject root = new JSONObject();
            root.put("experiment",
                    "S24 Ultra Detection");
            root.put("device",
                    "Samsung S24 Ultra");
            root.put("model",    modelName);
            root.put("timestamp", ts);
            root.put("results",  allResultsJson);
            jw.write(root.toString(2));
            jw.close();

            Toast.makeText(this,
                    "Saved: " + base + ".txt",
                    Toast.LENGTH_LONG).show();

            // Reset
            allResultsText = new StringBuilder();
            allResultsJson = new JSONArray();
            hasResults     = false;
            tvResults.setText("");
            btnSave.setVisibility(View.GONE);
            btnReset.setVisibility(View.GONE);
            tvStatus.setText(
                    "✅ Saved! Ready for next run.");

        } catch (Exception e) {
            Toast.makeText(this,
                    "Save error: " + e.getMessage(),
                    Toast.LENGTH_LONG).show();
        }
    }

    // ── Helpers ──────────────────────────────────────

    private void setRunningState(boolean running) {
        progressBar.setVisibility(
                running ? View.VISIBLE : View.GONE);
        btnRun.setEnabled(!running);
        btnPickVideo.setEnabled(!running);
        btnModelV8.setEnabled(!running);
        btnModelV11.setEnabled(!running);
        btnModelV26.setEnabled(!running);
        btnModelDFineN.setEnabled(!running);
        btnModelDFineS.setEnabled(!running);
        btnRuns1.setEnabled(!running);
        btnRuns3.setEnabled(!running);
        btnRuns5.setEnabled(!running);
    }

    private void closeDetectors() {
        if (yoloDetector  != null) {
            yoloDetector.close();
            yoloDetector = null;
        }
        if (dfineDetector != null) {
            dfineDetector.close();
            dfineDetector = null;
        }
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        closeDetectors();
    }

    // ════════════════════════════════════════════════
// ON-DEVICE VLM SECTION
// ════════════════════════════════════════════════

    private void selectVlm(int index) {
        selectedVlmIndex = index;
        vlmModelPath     = null;
        vlmModelUri      = null;
        tvVlmModelStatus.setText(
                "Model file: not loaded");
        updateVlmButtons();
    }

    private void updateVlmButtons() {
        int ic = 0xFF16213e, ac = 0xFF0f3460;
        int it = 0xFFaaaaaa, at = 0xFF4fc3f7;
        setBtn(btnVlmFastVLM,
                selectedVlmIndex == 0, ac, ic, at, it);
        setBtn(btnVlmE2B,
                selectedVlmIndex == 1, ac, ic, at, it);
        setBtn(btnVlmE4B,
                selectedVlmIndex == 2, ac, ic, at, it);
        tvVlmCurrentModel.setText(
                "Active VLM: "
                        + VLM_NAMES[selectedVlmIndex]);
    }

    private File copyUriToCache(Uri uri,
                                String fileName) throws IOException {
        File outFile = new File(
                getCacheDir(), fileName);
        InputStream is =
                getContentResolver()
                        .openInputStream(uri);
        FileOutputStream fos =
                new FileOutputStream(outFile);
        byte[] buf = new byte[8192];
        int len;
        while ((len = is.read(buf)) != -1)
            fos.write(buf, 0, len);
        fos.close();
        is.close();
        return outFile;
    }

    private void runVlmDetection() {
        setVlmRunningState(true);
        tvVlmOnDeviceStatus.setText(
                "Initializing "
                        + VLM_NAMES[selectedVlmIndex]
                        + "...");

        new AsyncTask<Void, String, String>() {

            VlmRunner vlmRunner = null;

            @Override
            protected String doInBackground(
                    Void... v) {
                StringBuilder sb =
                        new StringBuilder();
                try {
                    publishProgress(
                            "Extracting frames...");
                    List<Bitmap> frames =
                            extractFrames(
                                    vlmVideoUri,
                                    VLM_FRAMES_LIMIT);

                    String videoName =
                            vlmVideoUri
                                    .getLastPathSegment();

                    sb.append("=== ")
                            .append(VLM_NAMES[
                                    selectedVlmIndex])
                            .append(" | ")
                            .append(videoName)
                            .append(" ===\n");

                    publishProgress("Extracted "
                            + frames.size()
                            + " frames. Loading model...");

                    vlmRunner = new VlmRunner(
                            MainActivity.this);
                    vlmRunner.loadModel(vlmModelPath,
                            getApplicationInfo().nativeLibraryDir);

                    publishProgress(
                            "Model loaded! Running"
                                    + " inference on "
                                    + frames.size()
                                    + " frames...");

                    long totalLat = 0;

                    for (int i = 0;
                         i < frames.size(); i++) {
                        Bitmap frame = frames.get(i);

                        long start =
                                System.currentTimeMillis();

                        String response =
                                vlmRunner.runOnFrame(frame);

                        long lat =
                                System.currentTimeMillis()
                                        - start;
                        totalLat += lat;

                        String line = String.format(
                                "  Frame %2d | %4dms | %s",
                                i + 1, lat,
                                response.trim());
                        publishProgress(line);
                        sb.append(line).append("\n");
                    }

                    double avgLat =
                            (double) totalLat
                                    / frames.size();
                    double fps = avgLat > 0
                            ? 1000.0 / avgLat : 0;

                    String summary = String.format(
                            "SUMMARY: Avg=%.1fms"
                                    + " FPS=%.2f Frames=%d\n",
                            avgLat, fps, frames.size());
                    sb.append(summary);
                    publishProgress(summary.trim());

                    for (Bitmap b : frames)
                        b.recycle();

                } catch (Exception e) {
                    sb.append("ERROR: ")
                            .append(e.getMessage());
                    publishProgress(
                            "ERROR: " + e.getMessage());
                } finally {
                    if (vlmRunner != null)
                        vlmRunner.close();
                }
                return sb.toString();
            }

            @Override
            protected void onProgressUpdate(
                    String... v) {
                tvVlmOnDeviceStatus.setText(v[0]);
            }

            @Override
            protected void onPostExecute(
                    String result) {
                vlmResultsText.append(result)
                        .append("\n");
                tvVlmOnDeviceResults.setText(
                        vlmResultsText.toString());
                setVlmRunningState(false);
                hasVlmResults = true;
                btnVlmOnDeviceSave
                        .setVisibility(View.VISIBLE);
                btnVlmOnDeviceReset
                        .setVisibility(View.VISIBLE);
                tvVlmOnDeviceStatus.setText(
                        "✅ Done! "
                                + VLM_NAMES[selectedVlmIndex]);
            }
        }.execute();
    }

    private void saveVlmResults() {
        if (!hasVlmResults) return;
        try {
            String mn = VLM_NAMES[selectedVlmIndex]
                    .toLowerCase()
                    .replace(" ", "_")
                    .replace(".", "");
            String ts = new SimpleDateFormat(
                    "yyyyMMdd_HHmmss", Locale.US)
                    .format(new Date());
            String base = "aras_vlm_ondevice_"
                    + mn + "_" + ts;

            File dl = Environment
                    .getExternalStoragePublicDirectory(
                            Environment.DIRECTORY_DOWNLOADS);

            File txt = new File(dl, base + ".txt");
            FileWriter fw = new FileWriter(txt);
            fw.write("ARAS — On-Device VLM"
                    + " Experiment\n");
            fw.write("Model: "
                    + VLM_NAMES[selectedVlmIndex]
                    + "\n");
            fw.write("Device: Samsung S24 Ultra\n");
            fw.write("Date: " + new Date() + "\n\n");
            fw.write(vlmResultsText.toString());
            fw.close();

            Toast.makeText(this,
                    "Saved: " + base + ".txt",
                    Toast.LENGTH_LONG).show();

            // Reset
            vlmResultsText = new StringBuilder();
            hasVlmResults  = false;
            tvVlmOnDeviceResults.setText("");
            btnVlmOnDeviceSave
                    .setVisibility(View.GONE);
            btnVlmOnDeviceReset
                    .setVisibility(View.GONE);
            tvVlmOnDeviceStatus.setText(
                    "Saved! Select next model.");

        } catch (Exception e) {
            Toast.makeText(this,
                    "Save error: " + e.getMessage(),
                    Toast.LENGTH_LONG).show();
        }
    }

    private void setVlmRunningState(
            boolean running) {
        vlmOnDeviceProgressBar.setVisibility(
                running ? View.VISIBLE : View.GONE);
        btnVlmRun.setEnabled(!running);
        btnVlmLoadModel.setEnabled(!running);
        btnVlmPickVideo.setEnabled(!running);
        btnVlmFastVLM.setEnabled(!running);
        btnVlmE2B.setEnabled(!running);
        btnVlmE4B.setEnabled(!running);
    }

    private static final String[] VLM_DOWNLOAD_URLS = {
            "https://huggingface.co/litert-community/FastVLM-0.5B/resolve/main/FastVLM-0.5B.litertlm",
            "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it.litertlm",
            "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/main/gemma-4-E4B-it.litertlm"
    };

    private static final String[] VLM_FILE_NAMES = {
            "FastVLM-0.5B.litertlm",
            "gemma-4-E2B-it.litertlm",
            "gemma-4-E4B-it.litertlm"
    };

    private void downloadVlmModel() {
        String fileName = VLM_FILE_NAMES[selectedVlmIndex];
        File dlDir = Environment
                .getExternalStoragePublicDirectory(
                        Environment.DIRECTORY_DOWNLOADS);
        File outFile = new File(dlDir, fileName);

        // Check if already downloaded
        if (outFile.exists() && outFile.length() > 1024 * 1024) {
            vlmModelPath = outFile.getAbsolutePath();
            tvVlmModelStatus.setText(
                    "✅ Model ready: " + fileName);
            Toast.makeText(this,
                    "Model already downloaded!",
                    Toast.LENGTH_SHORT).show();
            return;
        }

        // Start download
        btnVlmDownload.setEnabled(false);
        btnVlmLoadModel.setEnabled(false);
        vlmDownloadProgressBar.setVisibility(View.VISIBLE);
        vlmDownloadProgressBar.setProgress(0);
        tvVlmDownloadProgress.setVisibility(View.VISIBLE);
        tvVlmDownloadProgress.setText("Starting download...");
        tvVlmModelStatus.setText("Downloading...");

        String url = VLM_DOWNLOAD_URLS[selectedVlmIndex];

        new AsyncTask<Void, int[], String>() {
            @Override
            protected String doInBackground(Void... v) {
                try {
                    java.net.URL downloadUrl =
                            new java.net.URL(url);
                    java.net.HttpURLConnection conn =
                            (java.net.HttpURLConnection)
                                    downloadUrl.openConnection();
                    conn.setInstanceFollowRedirects(true);
                    conn.connect();

                    int fileLength =
                            conn.getContentLength();
                    InputStream input =
                            conn.getInputStream();
                    FileOutputStream output =
                            new FileOutputStream(outFile);

                    byte[] buffer = new byte[8192];
                    long total = 0;
                    int count;
                    while ((count =
                            input.read(buffer)) != -1) {
                        total += count;
                        output.write(buffer, 0, count);
                        if (fileLength > 0) {
                            int pct = (int)
                                    (total * 100 / fileLength);
                            int mb = (int)
                                    (total / (1024 * 1024));
                            int totalMb = (int)
                                    (fileLength / (1024 * 1024));
                            publishProgress(
                                    new int[]{pct, mb, totalMb});
                        }
                    }
                    output.close();
                    input.close();
                    return outFile.getAbsolutePath();
                } catch (Exception e) {
                    if (outFile.exists())
                        outFile.delete();
                    return "ERROR: " + e.getMessage();
                }
            }

            @Override
            protected void onProgressUpdate(
                    int[]... v) {
                int pct    = v[0][0];
                int mb     = v[0][1];
                int totalMb = v[0][2];
                vlmDownloadProgressBar
                        .setProgress(pct);
                tvVlmDownloadProgress.setText(
                        mb + " MB / " + totalMb
                                + " MB (" + pct + "%)");
            }

            @Override
            protected void onPostExecute(
                    String result) {
                vlmDownloadProgressBar
                        .setVisibility(View.GONE);
                tvVlmDownloadProgress
                        .setVisibility(View.GONE);
                btnVlmDownload.setEnabled(true);
                btnVlmLoadModel.setEnabled(true);

                if (result.startsWith("ERROR")) {
                    tvVlmModelStatus.setText(result);
                    Toast.makeText(MainActivity.this,
                            result, Toast.LENGTH_LONG).show();
                } else {
                    vlmModelPath = result;
                    tvVlmModelStatus.setText(
                            "✅ Model ready: "
                                    + VLM_FILE_NAMES[selectedVlmIndex]);
                    Toast.makeText(MainActivity.this,
                            "Download complete!",
                            Toast.LENGTH_SHORT).show();
                }
            }
        }.execute();
    }
}