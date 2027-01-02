import java.io.ByteArrayOutputStream
import java.io.FileInputStream
import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

val keystorePropertiesFile = rootProject.file("keystore.properties")
val keystoreProperties = Properties().apply {
    if (keystorePropertiesFile.isFile) {
        FileInputStream(keystorePropertiesFile).use { load(it) }
    }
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
        versionCode = 10004
        versionName = "1.0.4"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    signingConfigs {
        val storeFilePath = keystoreProperties.getProperty("storeFile")?.trim().orEmpty()
        val storePwd = keystoreProperties.getProperty("storePassword").orEmpty()
        val alias = keystoreProperties.getProperty("keyAlias")?.trim().orEmpty()
        val keyPwd = keystoreProperties.getProperty("keyPassword").orEmpty()
        if (keystorePropertiesFile.isFile &&
            storeFilePath.isNotEmpty() &&
            storePwd.isNotEmpty() &&
            alias.isNotEmpty() &&
            keyPwd.isNotEmpty()
        ) {
            val resolvedStoreFile = rootProject.file(storeFilePath)
            if (resolvedStoreFile.isFile) {
                create("release") {
                    storeFile = resolvedStoreFile
                    storePassword = storePwd
                    keyAlias = alias
                    keyPassword = keyPwd
                }
            }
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
            signingConfig = signingConfigs.findByName("release")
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
        buildConfig = true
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

val rerankAssetsOutDir = layout.buildDirectory.dir("generated/rerankAssets")
val syncRerankAssets by tasks.registering(Sync::class) {
    into(rerankAssetsOutDir)
    val v6FullFp16 = rootProject.file("assets-prebuilt/rerank_v6_ctx24/rerank_fp16.onnx")
    val v6FullManifest = rootProject.file("assets-prebuilt/rerank_v6_ctx24/rerank_manifest.json")
    val v5FullFp16 = rootProject.file("assets-prebuilt/rerank_v5_ctx24/rerank_fp16.onnx")
    val v5FullManifest = rootProject.file("assets-prebuilt/rerank_v5_ctx24/rerank_manifest.json")
    val v2Fp16 = rootProject.file("assets-prebuilt/rerank_v2_500k/rerank_fp16.onnx")
    val v2FusionManifest = rootProject.file("assets-prebuilt/rerank_v2_fusion/rerank_manifest.json")
    if (v6FullFp16.isFile && v6FullManifest.isFile) {
        from(rootProject.file("assets-prebuilt/rerank_v6_ctx24")) {
            include(
                "rerank_fp16.onnx",
                "char_vocab.json",
                "rerank_manifest.json",
                "fusion_head_unified_pmi_mlp.onnx",
                "fusion_head_unified_pmi_linear.json",
            )
            into("models/rerank_v6_ctx24")
        }
    } else if (v5FullFp16.isFile && v5FullManifest.isFile) {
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
        val outDir = rerankAssetsOutDir.get().asFile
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

android.sourceSets.getByName("main").assets.srcDir(rerankAssetsOutDir)

tasks.matching {
    it.name == "mergeDebugAssets" ||
        it.name == "generateDebugAssets" ||
        it.name == "mergeReleaseAssets" ||
        it.name == "generateReleaseAssets" ||
        it.name == "generateReleaseLintVitalReportModel" ||
        it.name == "lintVitalAnalyzeRelease" ||
        it.name == "generateReleaseLintReportModel" ||
        it.name == "lintAnalyzeRelease" ||
        it.name == "generateDebugLintReportModel" ||
        it.name == "lintAnalyzeDebug"
}.configureEach {
    dependsOn(syncRerankAssets)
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
