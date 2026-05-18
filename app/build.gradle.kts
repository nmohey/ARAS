plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.aras.s24app"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.aras.s24app"
        minSdk = 26
        targetSdk = 36
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }

    aaptOptions {
        noCompress += listOf("tflite", "onnx", "data")
    }
}

dependencies {
    implementation("androidx.appcompat:appcompat:1.6.1")
    implementation("com.google.android.material:material:1.11.0")
    implementation("androidx.constraintlayout:constraintlayout:2.1.4")

    // LiteRT (TFLite successor) for YOLO models
    implementation("com.google.ai.edge.litert:litert:1.4.1")

    // LiteRT-LM for on-device VLM inference
    implementation("com.google.ai.edge.litertlm:litertlm-android:0.10.2")

    // ONNX Runtime Mobile for D-FINE models
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")

    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.1.5")
    androidTestImplementation("androidx.test.espresso:espresso-core:3.5.1")
}