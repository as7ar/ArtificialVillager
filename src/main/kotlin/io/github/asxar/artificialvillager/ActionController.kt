package io.github.asxar.artificialvillager

import org.bukkit.Bukkit
import org.bukkit.Location
import org.bukkit.entity.Villager
import org.bukkit.plugin.java.JavaPlugin
import kotlin.math.sqrt

class ActionController(private val plugin: JavaPlugin) {
    fun apply(decision: VillagerDecision) {
        check(Bukkit.isPrimaryThread()) { "Villager actions must run on the server thread" }

        val villager = Bukkit.getEntity(decision.id) as? Villager ?: return
        if (!villager.isValid || villager.isDead) return

        val location = villager.location
        if (plugin.config.getBoolean("logging.villager-details", true)) {
            plugin.logger.info(
                "Villager ${decision.id} at ${villager.world.name} " +
                    "(${"%.1f".format(location.x)}, ${"%.1f".format(location.y)}, ${"%.1f".format(location.z)}): " +
                    "action=${decision.action}, confidence=${"%.3f".format(decision.confidence)}, reason=${decision.reason}"
            )
        }

        if (decision.action !in setOf("seek_light", "retreat", "explore")) return
        if (decision.confidence < 0.2) {
            plugin.logger.fine("Ignored low-confidence decision for villager ${decision.id}: ${decision.confidence}")
            return
        }

        val radius = plugin.config.getDouble("simulation.movement-radius", 8.0).coerceIn(2.0, 16.0)
        val speed = plugin.config.getDouble("simulation.movement-speed", 0.8).coerceIn(0.1, 1.5)
        val dx = decision.dx.coerceIn(-1.0, 1.0)
        val dz = decision.dz.coerceIn(-1.0, 1.0)
        val length = sqrt(dx * dx + dz * dz)
        if (length < 0.1) return

        val destination = villager.location.clone().add(dx / length * radius, 0.0, dz / length * radius)
        destination.y = villager.world.getHighestBlockYAt(destination) + 1.0
        if (!isSafeDestination(villager, destination)) {
            plugin.logger.fine("Rejected unsafe destination for villager ${decision.id}: ${destination.blockX}, ${destination.blockY}, ${destination.blockZ}")
            return
        }

        villager.pathfinder.moveTo(destination, speed)
        plugin.logger.info(
            "Moving villager ${decision.id} toward " +
                "${destination.world?.name} (${destination.blockX}, ${destination.blockY}, ${destination.blockZ})"
        )
    }

    private fun isSafeDestination(villager: Villager, destination: Location): Boolean {
        if (destination.world != villager.world) return false
        if (destination.block.isLiquid || !destination.block.isPassable) return false
        if (!destination.clone().add(0.0, 1.0, 0.0).block.isPassable) return false
        if (destination.block.lightLevel <= 3) return false
        return true
    }
}
