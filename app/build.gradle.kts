import java.io.ByteArrayOutputStream

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.typeneo.ime"
    compileSdk = 35
    buildToolsVersion = "35.0.0"
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "com.typeneo.ime"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0-wave0"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = ".dev"
            versionNameSuffix = "-dev"
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
        }
    }

    buildFeatures {
        aidl = true
    }

    packaging {
        jniLibs {
            useLegacyPackaging = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }
}

val debugRerankAssetsOutDir = layout.buildDirectory.dir("generated/debugRerankAssets")
val syncDebugRerankAssets by tasks.registering(Sync::class) {
    into(debugRerankAssetsOutDir)
    val v5FullFp16 = rootProject.file("assets-prebuilt/rerank_v5_ctx24/rerank_fp16.onnx")
    val v5FullManifest = rootProject.file("assets-prebuilt/rerank_v5_ctx24/rerank_manifest.json")
    val v2Fp16 = rootProject.file("assets-prebuilt/rerank_v2_500k/rerank_fp16.onnx")
    val v2FusionManifest = rootProject.file("assets-prebuilt/rerank_v2_fusion/rerank_manifest.json")
    if (v5FullFp16.isFile && v5FullManifest.isFile) {
        from(rootProject.file("assets-prebuilt/rerank_v5_ctx24")) {
            include(
                "rerank_fp16.onnx",
                "char_vocab.json",
                "rerank_manifest.json",
                "fusion_head_unified_pmi_mlp.onnx",
                "fusion_head_unified_pmi_linear.json",
            )
            into("models/rerank_v5_ctx24")
        }
    } else if (v2Fp16.isFile && v2FusionManifest.isFile) {
        from(rootProject.file("assets-prebuilt/rerank_v2_500k")) {
            include("rerank_fp16.onnx", "char_vocab.json")
            into("models/rerank_v2_500k")
        }
        from(rootProject.file("assets-prebuilt/rerank_v2_fusion")) {
            include(
                "rerank_manifest.json",
                "fusion_head_unified_pmi_mlp.onnx",
                "fusion_head_unified_pmi_linear.json",
            )
            into("models/rerank_v2_fusion")
        }
    }
    doLast {
        // Normalize CRLF -> LF on staged JSON copies only (never touching assets-prebuilt/)
        // so Rust SHA-256 verification matches the LF-hashed manifest entries.
        val outDir = debugRerankAssetsOutDir.get().asFile
        outDir.walkTopDown()
            .filter { it.isFile && it.extension.equals("json", ignoreCase = true) }
            .forEach { file ->
                val bytes = file.readBytes()
                var hasCrLf = false
                for (i in 0 until bytes.size - 1) {
                    if (bytes[i] == '\r'.code.toByte() && bytes[i + 1] == '\n'.code.toByte()) {
                        hasCrLf = true
                        break
                    }
                }
                if (hasCrLf) {
                    val out = ByteArrayOutputStream(bytes.size)
                    var i = 0
                    while (i < bytes.size) {
                        if (bytes[i] == '\r'.code.toByte() && i + 1 < bytes.size && bytes[i + 1] == '\n'.code.toByte()) {
                            out.write('\n'.code)
                            i += 2
                        } else {
                            out.write(bytes[i].toInt())
                            i += 1
                        }
                    }
                    file.writeBytes(out.toByteArray())
                }
            }
    }
}

android.sourceSets.getByName("debug").assets.srcDir(debugRerankAssetsOutDir)

tasks.matching { it.name == "mergeDebugAssets" || it.name == "generateDebugAssets" }.configureEach {
    dependsOn(syncDebugRerankAssets)
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("net.java.dev.jna:jna:5.14.0@aar")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation(files("libs/sherpa-onnx-static-link-onnxruntime-2.0.4.aar"))

    testImplementation("junit:junit:4.13.2")
    testImplementation("net.java.dev.jna:jna:5.14.0")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.9.0")
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
    testImplementation("org.json:json:20240303")

    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test:core-ktx:1.6.1")
}
