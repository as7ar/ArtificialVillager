package io.github.asxar.artificialvillager

import org.bukkit.Bukkit
import org.bukkit.Location
import org.bukkit.entity.Villager
import org.bukkit.plugin.java.JavaPlugin
import kotlin.math.sqrt

class ActionController(private val plugin: JavaPlugin) {
    fun apply(decision: VillagerDecision) {
        check(Bukkit.isPrimaryThread()) { "Villager actions must run on the server thread" }

        if (decision.action !in setOf("seek_light", "retreat", "explore")) return

        val villager = Bukkit.getEntity(decision.id) as? Villager ?: return
        if (!villager.isValid || villager.isDead) return
        if (decision.confidence < 0.2) return

        val radius = plugin.config.getDouble("simulation.movement-radius", 8.0).coerceIn(2.0, 16.0)
        val speed = plugin.config.getDouble("simulation.movement-speed", 0.8).coerceIn(0.1, 1.5)
        val dx = decision.dx.coerceIn(-1.0, 1.0)
        val dz = decision.dz.coerceIn(-1.0, 1.0)
        val length = sqrt(dx * dx + dz * dz)
        if (length < 0.1) return

        val destination = villager.location.clone().add(dx / length * radius, 0.0, dz / length * radius)
        destination.y = villager.world.getHighestBlockYAt(destination) + 1.0
        if (!isSafeDestination(villager, destination)) return

        villager.pathfinder.moveTo(destination, speed)
    }

    private fun isSafeDestination(villager: Villager, destination: Location): Boolean {
        if (destination.world != villager.world) return false
        if (destination.block.isLiquid || !destination.block.isPassable) return false
        if (!destination.clone().add(0.0, 1.0, 0.0).block.isPassable) return false
        if (destination.block.lightLevel <= 3) return false
        return true
    }
}
