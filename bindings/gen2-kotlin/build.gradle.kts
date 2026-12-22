plugins {
    id("com.android.library") version "9.5.2"
}

android {
    namespace = "ai.gen2"
    compileSdk = 36
    defaultConfig {
        minSdk = 28
        ndk { abiFilters += "arm64-v8a" }
        consumerProguardFiles("consumer-rules.pro")
    }
    sourceSets["main"].jniLibs.setSrcDirs(listOf(providers.gradleProperty("gen2JniDir").orElse("src/main/jniLibs").get()))
}

dependencies { api("net.java.dev.jna:jna:5.17.0@aar") }

tasks.register<Sync>("deviceDependencies") {
    from(configurations.named("releaseRuntimeClasspath"))
    into(layout.buildDirectory.dir("deviceDependencies"))
}
