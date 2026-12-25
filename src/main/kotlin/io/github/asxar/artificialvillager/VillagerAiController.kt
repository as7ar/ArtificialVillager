package io.github.asxar.artificialvillager

import org.bukkit.Bukkit
import org.bukkit.entity.Villager
import org.bukkit.event.EventHandler
import org.bukkit.event.EventPriority
import org.bukkit.event.Listener
import org.bukkit.event.entity.EntitySpawnEvent
import org.bukkit.event.world.ChunkLoadEvent
import org.bukkit.plugin.java.JavaPlugin

class VillagerAiController(
    private val plugin: JavaPlugin
) : Listener {
    fun disableVanillaGoals(villager: Villager) {
        if (!plugin.config.getBoolean("villagers.disable-vanilla-goals", true)) return
        if (!villager.isValid || villager.isDead) return

        val mobGoals = plugin.server.mobGoals
        val goals = mobGoals.getAllGoals(villager).toList()
        if (goals.isEmpty()) return

        goals.forEach { mobGoals.removeGoal(villager, it) }
        plugin.logger.fine("Removed ${goals.size} vanilla goals from villager ${villager.uniqueId}.")
    }

    @EventHandler(priority = EventPriority.MONITOR)
    fun onEntitySpawn(event: EntitySpawnEvent) {
        val villager = event.entity as? Villager ?: return
        Bukkit.getScheduler().runTask(plugin, Runnable {
            disableVanillaGoals(villager)
        })
    }

    @EventHandler(priority = EventPriority.MONITOR)
    fun onChunkLoad(event: ChunkLoadEvent) {
        event.chunk.entities
            .filterIsInstance<Villager>()
            .forEach(::disableVanillaGoals)
    }
}
