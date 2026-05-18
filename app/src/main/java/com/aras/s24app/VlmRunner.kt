package com.aras.s24app

import android.content.Context
import android.graphics.Bitmap
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.ByteArrayOutputStream

class VlmRunner(private val context: Context) {

    private var engine: Engine? = null

    fun loadModel(modelPath: String, nativeLibDir: String) {
        engine?.close()
        engine = null

        // Try GPU first
        try {
            val config = EngineConfig(
                modelPath = modelPath,
                backend = Backend.GPU(),
                visionBackend = Backend.GPU(),
                cacheDir = context.cacheDir.absolutePath
            )
            val e = Engine(config)
            e.initialize()
            engine = e
            return
        } catch (ex: Exception) {
            engine?.close()
            engine = null
        }

        // Fall back to CPU
        val config = EngineConfig(
            modelPath = modelPath,
            backend = Backend.CPU()
        )
        val e = Engine(config)
        e.initialize()
        engine = e
    }

    fun runOnFrame(bitmap: Bitmap): String {
        val eng = engine
            ?: return "ERROR: engine not initialized"

        val conversation = eng.createConversation()
        val response = conversation.sendMessage(
            "Give ONE short road safety tip. Max 8 words.")
        conversation.close()
        return response?.toString()?.trim() ?: "no response"
    }

    fun close() {
        engine?.close()
        engine = null
    }
}