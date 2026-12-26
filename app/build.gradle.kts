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
            abiFilters += listOf("arm64-v8a", "x86_64")
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = ".dev"
            versionNameSuffix = "-dev"
        }
    }

    buildFeatures {
        aidl = true
    }

    androidResources {
        noCompress += listOf("onnx", "tndat1", "tngm1", "tnenw1")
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
    val backbone = rootProject.file("assets-prebuilt/rerank_v2_500k/rerank_fp16.onnx")
    if (backbone.isFile) {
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

    testImplementation("junit:junit:4.13.2")
    testImplementation("net.java.dev.jna:jna:5.14.0")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.9.0")
    testImplementation("com.squareup.okhttp3:mockwebserver:4.12.0")
    testImplementation("org.json:json:20240303")

    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test:core-ktx:1.6.1")
}
