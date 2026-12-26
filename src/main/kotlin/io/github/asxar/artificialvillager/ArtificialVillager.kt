package io.github.asxar.artificialvillager

import org.bukkit.entity.Villager
import org.bukkit.plugin.java.JavaPlugin
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class ArtificialVillager : JavaPlugin() {
    private val running = AtomicBoolean(false)
    private val ioExecutor = Executors.newSingleThreadExecutor { task ->
        Thread(task, "ArtificialVillager-IO").apply { isDaemon = true }
    }

    private lateinit var engineClient: EngineClient
    private lateinit var observer: VillagerObserver
    private lateinit var needsManager: VillagerNeedsManager
    private lateinit var actionController: ActionController
    private lateinit var debugOverlay: VillagerDebugOverlay
    private lateinit var villagerAiController: VillagerAiController

    override fun onEnable() {
        saveDefaultConfig()

        engineClient = EngineClient(
            plugin = this,
            host = config.getString("engine.host", "127.0.0.1")!!,
            port = config.getInt("engine.port", 47621),
            connectTimeoutMs = config.getInt("engine.connect-timeout-ms", 1500),
            requestTimeoutMs = config.getInt("engine.request-timeout-ms", 1000),
            executor = ioExecutor
        )
        needsManager = VillagerNeedsManager(this)
        observer = VillagerObserver(this, needsManager)
        actionController = ActionController(this, needsManager)
        debugOverlay = VillagerDebugOverlay(this)
        debugOverlay.start()
        villagerAiController = VillagerAiController(this)
        server.pluginManager.registerEvents(villagerAiController, this)

        server.worlds
            .flatMap { it.getEntitiesByClass(Villager::class.java) }
            .forEach(villagerAiController::disableVanillaGoals)

        val interval = config.getLong("simulation.interval-ticks", 40L).coerceAtLeast(20L)
        running.set(true)
        server.scheduler.runTaskTimer(this, Runnable(::collectAndDecide), 40L, interval)

        logger.info("Artificial Villager enabled. Rust engine target: ${config.getString("engine.host")}:${config.getInt("engine.port")}")
    }

    private fun collectAndDecide() {
        if (!running.get()) return

        val batchSize = config.getInt("simulation.max-villagers-per-batch", 64).coerceIn(1, 256)
        val observations = observer.collect(server.worlds, batchSize)
        val deaths = villagerAiController.drainDeaths()
        if (observations.isEmpty() && deaths.isEmpty()) return
        val failures = actionController.drainFailures()

        val observationsById = observations.associateBy { it.id }
        engineClient.decide(
            observations,
            deaths,
            failures,
            onFailure = {
                villagerAiController.restoreDeaths(deaths)
                server.scheduler.runTask(this, Runnable { actionController.restoreFailures(failures) })
            }
        ) { decisions ->
            if (!running.get()) return@decide
            decisions.forEach { decision ->
                observationsById[decision.id]?.let { debugOverlay.update(it, decision) }
                actionController.apply(decision)
            }
        }
    }

    override fun onDisable() {
        running.set(false)
        if (::debugOverlay.isInitialized) debugOverlay.close()
        if (::engineClient.isInitialized) engineClient.close()
        ioExecutor.shutdownNow()
        logger.info("Artificial Villager disabled.")
    }
}
