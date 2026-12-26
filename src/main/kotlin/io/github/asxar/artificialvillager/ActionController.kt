package io.github.asxar.artificialvillager

import org.bukkit.Bukkit
import org.bukkit.Location
import org.bukkit.entity.Monster
import org.bukkit.entity.Villager
import org.bukkit.plugin.java.JavaPlugin
import java.util.UUID
import kotlin.math.sqrt

class ActionController(private val plugin: JavaPlugin, private val needsManager: VillagerNeedsManager) {
    private val lastActions = mutableMapOf<UUID, String>()
    private val pendingShelters = mutableMapOf<UUID, Location>()

    private val failures = mutableSetOf<UUID>()

    fun drainFailures(): List<UUID> = failures.toList().also { failures.clear() }

    fun restoreFailures(ids: List<UUID>) {
        failures.addAll(ids)
    }

    fun apply(decision: VillagerDecision) {
        check(Bukkit.isPrimaryThread()) { "Villager actions must run on the server thread" }

        val villager = Bukkit.getEntity(decision.id) as? Villager ?: run {
            pendingShelters.remove(decision.id)
            lastActions.remove(decision.id)
            return
        }
        if (!villager.isValid || villager.isDead) {
            pendingShelters.remove(decision.id)
            lastActions.remove(decision.id)
            return
        }

        completeShelterIfReached(villager)

        val location = villager.location
        val previousAction = lastActions.put(decision.id, decision.action)
        if (plugin.config.getBoolean("logging.villager-details", false) && previousAction != decision.action) {
            plugin.logger.info(
                "Villager ${decision.id}: ${previousAction ?: "none"} -> ${decision.action}"
            )
        }

        when (decision.action) {
            "eat" -> {
                if (!needsManager.eat(villager)) failures.add(decision.id)
                return
            }
            "rest" -> {
                needsManager.startResting(villager)
                return
            }
            "gather_food" -> {
                needsManager.stopResting(villager)
                if (needsManager.harvestFoodNearby(villager)) return
            }
            "retreat", "seek_light", "socialize" -> needsManager.stopResting(villager)
            else -> {
                needsManager.stopResting(villager)
                return
            }
        }

        val radius = plugin.config.getDouble("simulation.movement-radius", 8.0).coerceIn(2.0, 16.0)
        val speed = plugin.config.getDouble("simulation.movement-speed", 0.8).coerceIn(0.1, 1.5)
        val dx = decision.dx.coerceIn(-1.0, 1.0)
        val dz = decision.dz.coerceIn(-1.0, 1.0)
        val length = sqrt(dx * dx + dz * dz)
        if (length < 0.1) {
            failures.add(decision.id)
            return
        }

        val socializing = decision.action == "socialize"
        val travelDistance = if (decision.shelterTarget || decision.foodTarget || socializing) {
            minOf(radius, decision.targetDistance.coerceAtLeast(1.0))
        } else {
            radius
        }
        val destination = villager.location.clone().add(dx / length * travelDistance, 0.0, dz / length * travelDistance)
        destination.y = if (decision.homeTarget || decision.foodTarget || socializing) {
            location.y
        } else {
            villager.world.getHighestBlockYAt(destination) + 1.0
        }
        if (!isSafeDestination(villager, destination, decision.action == "retreat")) {
            plugin.logger.fine("Rejected unsafe destination for villager ${decision.id}: ${destination.blockX}, ${destination.blockY}, ${destination.blockZ}")
            failures.add(decision.id)
            return
        }

        if (!villager.pathfinder.moveTo(destination, speed)) {
            failures.add(decision.id)
            return
        }
        if (decision.shelterTarget) pendingShelters[decision.id] = destination.clone()
        plugin.logger.fine(
            "Moving villager ${decision.id} toward " +
                "${destination.world?.name} (${destination.blockX}, ${destination.blockY}, ${destination.blockZ})" +
                if (decision.shelterTarget) " (shelter candidate)" else ""
        )
    }

    private fun completeShelterIfReached(villager: Villager) {
        val target = pendingShelters[villager.uniqueId] ?: return
        if (target.world != villager.world || target.distance(villager.location) > 2.5) return
        if (!isSheltered(villager)) return

        pendingShelters.remove(villager.uniqueId)
        plugin.logger.info("Villager ${villager.uniqueId} reached a safe shelter.")
    }

    private fun isSheltered(villager: Villager): Boolean {
        val location = villager.location
        val feet = location.block
        val roof = feet.getRelative(0, 2, 0)
        val floor = feet.getRelative(0, -1, 0)
        val walls = listOf(
            feet.getRelative(1, 0, 0),
            feet.getRelative(-1, 0, 0),
            feet.getRelative(0, 0, 1),
            feet.getRelative(0, 0, -1)
        ).count { it.type.isSolid }
        val hostileNearby = villager.world.getNearbyEntities(location, 8.0, 5.0, 8.0)
            .any { it is Monster }

        return feet.lightLevel >= 8 && roof.type.isSolid && floor.type.isSolid && walls >= 2 && !hostileNearby
    }

    private fun isSafeDestination(villager: Villager, destination: Location, fleeing: Boolean): Boolean {
        if (destination.world != villager.world) return false
        if (destination.block.isLiquid || !destination.block.isPassable) return false
        if (!destination.clone().add(0.0, 1.0, 0.0).block.isPassable) return false
        if (!fleeing && destination.block.lightLevel <= 3) return false
        return true
    }
}
