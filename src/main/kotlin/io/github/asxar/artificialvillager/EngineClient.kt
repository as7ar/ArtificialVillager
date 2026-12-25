package io.github.asxar.artificialvillager

import com.google.gson.Gson
import com.google.gson.JsonObject
import org.bukkit.plugin.java.JavaPlugin
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.InetSocketAddress
import java.net.Socket
import java.nio.charset.StandardCharsets
import java.util.UUID
import java.util.concurrent.ExecutorService

class EngineClient(
    private val plugin: JavaPlugin,
    private val host: String,
    private val port: Int,
    private val connectTimeoutMs: Int,
    private val requestTimeoutMs: Int,
    private val executor: ExecutorService
) {
    private val gson = Gson()

    @Volatile
    private var closed = false

    @Volatile
    private var engineAvailable = false

    fun decide(
        observations: List<VillagerObservation>,
        callback: (List<VillagerDecision>) -> Unit
    ) {
        if (closed || observations.isEmpty()) return

        executor.execute {
            val decisions = runCatching { request(buildDecisionRequest(observations)) }
                .onFailure {
                    val state = if (engineAvailable) "connection lost" else "unavailable"
                    plugin.logger.warning("Rust AI engine is $state at $host:$port: ${it.message}. Retrying on the next cycle.")
                    engineAvailable = false
                }
                .getOrNull() ?: return@execute

            if (!engineAvailable) {
                plugin.logger.info("Connected to Rust AI engine at $host:$port")
            }
            engineAvailable = true
            plugin.logger.info("Rust AI engine processed ${observations.size} villagers and returned ${decisions.size} decisions.")

            plugin.server.scheduler.runTask(plugin, Runnable {
                if (!closed && plugin.isEnabled) callback(decisions)
            })
        }
    }

    fun reward(id: UUID, value: Double, reason: String) {
        if (closed) return
        executor.execute {
            runCatching {
                request(JsonObject().apply {
                    addProperty("type", "reward")
                    addProperty("id", id.toString())
                    addProperty("reward", value)
                    addProperty("reason", reason)
                })
            }.onFailure {
                plugin.logger.warning("Failed to send reward for villager $id: ${it.message}")
            }
        }
    }

    private fun buildDecisionRequest(observations: List<VillagerObservation>) = JsonObject().apply {
        addProperty("type", "decide")
        add("villagers", gson.toJsonTree(observations))
    }

    private fun request(payload: JsonObject): List<VillagerDecision> {
        Socket().use { socket ->
            socket.connect(InetSocketAddress(host, port), connectTimeoutMs)
            socket.soTimeout = requestTimeoutMs

            val writer = BufferedWriter(OutputStreamWriter(socket.getOutputStream(), StandardCharsets.UTF_8))
            val reader = BufferedReader(InputStreamReader(socket.getInputStream(), StandardCharsets.UTF_8))

            writer.write(gson.toJson(payload))
            writer.newLine()
            writer.flush()

            val response = reader.readLine() ?: error("Engine closed the connection without a response")
            val root = gson.fromJson(response, JsonObject::class.java)
            return when (root.get("type")?.asString) {
                "decisions" -> root.getAsJsonArray("decisions")
                    .map { gson.fromJson(it, VillagerDecision::class.java) }
                "reward_recorded" -> emptyList()
                else -> error("Unexpected engine response: ${root.get("error")?.asString ?: response}")
            }
        }
    }

    fun close() {
        closed = true
    }
}
