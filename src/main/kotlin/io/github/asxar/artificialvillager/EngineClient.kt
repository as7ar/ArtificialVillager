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

    private var lastFailure: String? = null

    fun decide(
        observations: List<VillagerObservation>,
        deaths: List<UUID>,
        failures: List<UUID>,
        onFailure: () -> Unit,
        callback: (List<VillagerDecision>) -> Unit
    ) {
        if (closed) return

        executor.execute {
            val decisions = runCatching { request(buildDecisionRequest(observations, deaths, failures)) }
                .onFailure {
                    val failure = it.message ?: it.javaClass.simpleName
                    if (engineAvailable || lastFailure != failure) {
                        plugin.logger.warning("Rust AI engine unavailable at $host:$port: $failure. Retrying.")
                    }
                    lastFailure = failure
                    engineAvailable = false
                    onFailure()
                }
                .getOrNull() ?: return@execute

            if (!engineAvailable) {
                plugin.logger.info("Connected to Rust AI engine at $host:$port")
            }
            engineAvailable = true
            lastFailure = null

            plugin.server.scheduler.runTask(plugin, Runnable {
                if (!closed && plugin.isEnabled) callback(decisions)
            })
        }
    }

    private fun buildDecisionRequest(
        observations: List<VillagerObservation>,
        deaths: List<UUID>,
        failures: List<UUID>
    ) = JsonObject().apply {
        addProperty("type", "decide")
        addProperty("protocolVersion", 6)
        add("villagers", gson.toJsonTree(observations))
        add("deaths", gson.toJsonTree(deaths.map(UUID::toString)))
        add("failures", gson.toJsonTree(failures.map(UUID::toString)))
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
            if (root.get("protocolVersion")?.asInt != 6) {
                error("Unsupported engine protocol version: ${root.get("protocolVersion")?.asString ?: "missing"}")
            }
            if (root.get("type") != null && root.get("type").asString == "decisions") {
                return root.getAsJsonArray("decisions")
                    .map { gson.fromJson(it, VillagerDecision::class.java) }
            }
            error("Unexpected engine response: ${root.get("error")?.asString ?: response}")
        }
    }

    fun close() {
        closed = true
    }
}
