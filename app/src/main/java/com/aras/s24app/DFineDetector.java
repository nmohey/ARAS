package com.aras.s24app;

import java.nio.LongBuffer;
import android.content.Context;
import android.graphics.Bitmap;
import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

public class DFineDetector {

    private static final int   INPUT_SIZE  = 640;
    private static final int   NUM_CLASSES = 80;
    private static final float CONF_THRESH = 0.40f;

    private static final String[] CLASS_NAMES = {
            "person","bicycle","car","motorcycle","airplane","bus","train","truck",
            "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
            "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
            "backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard",
            "sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
            "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl",
            "banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza",
            "donut","cake","chair","couch","potted plant","bed","dining table","toilet",
            "tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
            "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
            "hair drier","toothbrush"
    };

    private static final Set<Integer> RELEVANT_IDS =
            new HashSet<>(Arrays.asList(0,1,2,3,5,6,7,9,11,16));

    public static class Detection {
        public String label;
        public float  confidence;
        public float  x1, y1, x2, y2;
        Detection(String l, float c,
                  float x1, float y1,
                  float x2, float y2) {
            this.label = l; this.confidence = c;
            this.x1 = x1; this.y1 = y1;
            this.x2 = x2; this.y2 = y2;
        }
    }

    private OrtEnvironment env;
    private OrtSession     session;
    private String         modelName;

    public DFineDetector(Context context,
                         String onnxFileName,
                         String modelName) throws Exception {
        this.modelName = modelName;

        // Copy ONNX + data file to cache so ONNX
        // Runtime can find the external data
        File onnxFile = copyAssetToCache(
                context, onnxFileName);
        // Also copy the .data file if it exists
        String dataFileName = onnxFileName + ".data";
        try {
            copyAssetToCache(context, dataFileName);
        } catch (IOException ignored) {}

        env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions opts =
                new OrtSession.SessionOptions();
        opts.setIntraOpNumThreads(4);
        session = env.createSession(
                onnxFile.getAbsolutePath(), opts);
    }

    private File copyAssetToCache(Context context,
                                  String fileName) throws IOException {
        File outFile = new File(
                context.getCacheDir(), fileName);
        if (outFile.exists()) return outFile;
        InputStream is =
                context.getAssets().open(fileName);
        FileOutputStream fos =
                new FileOutputStream(outFile);
        byte[] buf = new byte[4096];
        int len;
        while ((len = is.read(buf)) != -1)
            fos.write(buf, 0, len);
        fos.close();
        is.close();
        return outFile;
    }

    public String getModelName() { return modelName; }

    public List<Detection> detect(
            Bitmap bitmap) throws Exception {

        // Resize to 640x640
        Bitmap resized = Bitmap.createScaledBitmap(
                bitmap, INPUT_SIZE, INPUT_SIZE, true);

        // Build image float buffer [1,3,640,640]
        // D-FINE expects CHW format normalized 0-1
        int pixels = INPUT_SIZE * INPUT_SIZE;
        float[] imgData = new float[3 * pixels];
        int[] pixelArr = new int[pixels];
        resized.getPixels(pixelArr, 0, INPUT_SIZE,
                0, 0, INPUT_SIZE, INPUT_SIZE);
        for (int i = 0; i < pixels; i++) {
            int p = pixelArr[i];
            imgData[i]             =
                    ((p >> 16) & 0xFF) / 255.0f; // R
            imgData[pixels + i]    =
                    ((p >> 8)  & 0xFF) / 255.0f; // G
            imgData[2*pixels + i]  =
                    (p         & 0xFF) / 255.0f; // B
        }

        // Image tensor [1, 3, 640, 640]
        long[] imageShape = {1, 3,
                INPUT_SIZE, INPUT_SIZE};
        FloatBuffer imgBuf =
                FloatBuffer.wrap(imgData);
        OnnxTensor imageTensor =
                OnnxTensor.createTensor(
                        env, imgBuf, imageShape);

        // Size tensor [1, 2] as int64
        long[] sizeData = {INPUT_SIZE, INPUT_SIZE};
        long[] sizeShape = {1, 2};
        LongBuffer sizeBuf =
                LongBuffer.wrap(sizeData);
        OnnxTensor sizeTensor =
                OnnxTensor.createTensor(
                        env, sizeBuf, sizeShape);

        // Run inference
        Map<String, OnnxTensor> inputs =
                new HashMap<>();
        inputs.put("images",            imageTensor);
        inputs.put("orig_target_sizes", sizeTensor);

        OrtSession.Result result =
                session.run(inputs);

        // Parse outputs
        // labels: [1, 300] int64
        // boxes:  [1, 300, 4] float (x1,y1,x2,y2)
        // scores: [1, 300] float
        long[][] labels = (long[][])
                result.get("labels").get().getValue();
        float[][][] boxes = (float[][][])
                result.get("boxes").get().getValue();
        float[][] scores = (float[][])
                result.get("scores").get().getValue();

        List<Detection> detections = new ArrayList<>();
        int numDets = labels[0].length;
        for (int i = 0; i < numDets; i++) {
            int   cls   = (int) labels[0][i];
            float score = scores[0][i];
            if (score < CONF_THRESH) continue;
            if (!RELEVANT_IDS.contains(cls)) continue;
            float x1 = boxes[0][i][0] / INPUT_SIZE;
            float y1 = boxes[0][i][1] / INPUT_SIZE;
            float x2 = boxes[0][i][2] / INPUT_SIZE;
            float y2 = boxes[0][i][3] / INPUT_SIZE;
            detections.add(new Detection(
                    CLASS_NAMES[cls], score,
                    x1, y1, x2, y2));
        }

        // Sort by confidence descending
        Collections.sort(detections,
                (a, b) -> Float.compare(
                        b.confidence, a.confidence));

        imageTensor.close();
        sizeTensor.close();
        result.close();

        return detections;
    }

    public void close() {
        try {
            if (session != null) session.close();
            if (env    != null) env.close();
        } catch (Exception ignored) {}
    }
}