package io.github.asxar.artificialvillager

import org.bukkit.Material
import org.bukkit.NamespacedKey
import org.bukkit.entity.Villager
import org.bukkit.inventory.ItemStack
import org.bukkit.persistence.PersistentDataType
import org.bukkit.plugin.java.JavaPlugin

class VillagerNeedsManager(plugin: JavaPlugin) {
    private val hungerKey = NamespacedKey(plugin, "need.hunger")
    private val energyKey = NamespacedKey(plugin, "need.energy")
    private val updatedKey = NamespacedKey(plugin, "needs.updated_at")
    private val restingKey = NamespacedKey(plugin, "needs.resting")

    fun update(villager: Villager, nearbyVillagers: Int, safety: Float): VillagerNeeds {
        val data = villager.persistentDataContainer
        val now = System.currentTimeMillis()
        val previous = data.get(updatedKey, PersistentDataType.LONG) ?: now
        val elapsed = ((now - previous).coerceAtLeast(0L) / 1000.0).coerceAtMost(300.0).toFloat()
        val hunger = ((data.get(hungerKey, PersistentDataType.FLOAT) ?: 0.15f) + elapsed * 0.00025f).coerceAtMost(1f)
        var energy = (data.get(energyKey, PersistentDataType.FLOAT) ?: 0.10f).coerceIn(0f, 1f)
        var resting = data.get(restingKey, PersistentDataType.BYTE)?.toInt() == 1

        energy = if (resting) (energy - elapsed * 0.0012f).coerceAtLeast(0f)
            else (energy + elapsed * 0.00018f).coerceAtMost(1f)
        if (safety >= 0.65f || energy <= 0.15f) resting = false

        data.set(hungerKey, PersistentDataType.FLOAT, hunger)
        data.set(energyKey, PersistentDataType.FLOAT, energy)
        data.set(updatedKey, PersistentDataType.LONG, now)
        data.set(restingKey, PersistentDataType.BYTE, if (resting) 1 else 0)

        val social = (1f - nearbyVillagers.coerceIn(0, 4) / 4f).coerceIn(0f, 1f)
        return VillagerNeeds(hunger, energy, safety, social)
    }

    fun hasFood(villager: Villager): Boolean = villager.inventory.contents.any(::isFood)

    fun eat(villager: Villager): Boolean {
        val inventory = villager.inventory
        val slot = inventory.contents.indexOfFirst(::isFood)
        if (slot < 0) return false
        val stack = inventory.getItem(slot) ?: return false
        if (stack.amount <= 1) inventory.setItem(slot, null)
        else {
            stack.amount -= 1
            inventory.setItem(slot, stack)
        }
        val data = villager.persistentDataContainer
        val hunger = data.get(hungerKey, PersistentDataType.FLOAT) ?: 0f
        data.set(hungerKey, PersistentDataType.FLOAT, (hunger - 0.65f).coerceAtLeast(0f))
        stopResting(villager)
        return true
    }

    fun startResting(villager: Villager) {
        villager.pathfinder.stopPathfinding()
        villager.persistentDataContainer.set(restingKey, PersistentDataType.BYTE, 1)
    }

    fun stopResting(villager: Villager) {
        villager.persistentDataContainer.set(restingKey, PersistentDataType.BYTE, 0)
    }

    private fun isFood(item: ItemStack?): Boolean =
        item != null && item.type in setOf(Material.BREAD, Material.CARROT, Material.POTATO, Material.BEETROOT)
}
