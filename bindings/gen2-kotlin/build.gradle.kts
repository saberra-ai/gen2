plugins {
    id("com.android.library") version "8.9.2"
    kotlin("android") version "2.1.20"
}
android {
    namespace = "ai.gen2"
    compileSdk = 35
    defaultConfig {
        minSdk = 24
        ndk { abiFilters += listOf("arm64-v8a", "x86_64") }
        consumerProguardFiles("consumer-rules.pro")
    }
}
dependencies { implementation("net.java.dev.jna:jna:5.17.0@aar") }
