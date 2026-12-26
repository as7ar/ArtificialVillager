package io.github.asxar.artificialvillager

import org.bukkit.Material
import org.bukkit.NamespacedKey
import org.bukkit.entity.Villager
import org.bukkit.block.data.Ageable
import org.bukkit.inventory.ItemStack
import org.bukkit.persistence.PersistentDataType
import org.bukkit.plugin.java.JavaPlugin

class VillagerNeedsManager(plugin: JavaPlugin) {
    private val hungerKey = NamespacedKey(plugin, "need.hunger")
    private val energyKey = NamespacedKey(plugin, "need.energy")
    private val updatedKey = NamespacedKey(plugin, "needs.updated_at")
    private val restingKey = NamespacedKey(plugin, "needs.resting")

    fun update(villager: Villager, nearbyVillagers: Int, safety: Float, threatened: Boolean): VillagerNeeds {
        val data = villager.persistentDataContainer
        val now = System.currentTimeMillis()
        val previous = data.get(updatedKey, PersistentDataType.LONG) ?: now
        val elapsed = ((now - previous).coerceAtLeast(0L) / 1000.0).coerceAtMost(300.0).toFloat()
        val hunger = ((data.get(hungerKey, PersistentDataType.FLOAT) ?: 0.15f) + elapsed * 0.00025f).coerceAtMost(1f)
        var energy = (data.get(energyKey, PersistentDataType.FLOAT) ?: 0.10f).coerceIn(0f, 1f)
        var resting = data.get(restingKey, PersistentDataType.BYTE)?.toInt() == 1

        energy = if (resting) (energy - elapsed * 0.0012f).coerceAtLeast(0f)
            else (energy + elapsed * 0.00018f).coerceAtMost(1f)
        if (threatened || energy <= 0.15f) resting = false

        data.set(hungerKey, PersistentDataType.FLOAT, hunger)
        data.set(energyKey, PersistentDataType.FLOAT, energy)
        data.set(updatedKey, PersistentDataType.LONG, now)
        data.set(restingKey, PersistentDataType.BYTE, if (resting) 1 else 0)

        val social = (1f - nearbyVillagers.coerceIn(0, 4) / 4f).coerceIn(0f, 1f)
        val items = villager.inventory.contents.filterNotNull().sumOf { it.amount }
        val wealth = 1f - (items / 64f).coerceIn(0f, 1f)
        val feet = villager.location.block
        val roofed = if (feet.getRelative(0, 2, 0).type.isSolid) 0.5f else 0f
        val comfort = (1f - roofed - feet.lightLevel / 30f).coerceIn(0f, 1f)
        return VillagerNeeds(hunger, energy, safety, social, wealth, comfort)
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

    fun harvestFoodNearby(villager: Villager): Boolean {
        val origin = villager.location
        val world = villager.world
        val crop = (origin.blockX - 2..origin.blockX + 2)
            .flatMap { x -> (origin.blockZ - 2..origin.blockZ + 2).map { z -> x to z } }
            .flatMap { (x, z) -> (origin.blockY - 1..origin.blockY + 1).map { y -> world.getBlockAt(x, y, z) } }
            .filter { it.type in FOOD_CROPS }
            .filter { (it.blockData as? Ageable)?.let { age -> age.age >= age.maximumAge } == true }
            .minByOrNull { it.location.distanceSquared(origin) }
            ?: return false

        val produce = when (crop.type) {
            Material.WHEAT -> Material.WHEAT
            Material.CARROTS -> Material.CARROT
            Material.POTATOES -> Material.POTATO
            Material.BEETROOTS -> Material.BEETROOT
            else -> return false
        }
        val ageable = crop.blockData as Ageable
        ageable.age = 0
        crop.blockData = ageable
        villager.inventory.addItem(ItemStack(produce, 1)).values.forEach {
            world.dropItemNaturally(villager.location, it)
        }
        return true
    }

    fun startResting(villager: Villager) {
        villager.pathfinder.stopPathfinding()
        villager.persistentDataContainer.set(restingKey, PersistentDataType.BYTE, 1)
    }

    fun stopResting(villager: Villager) {
        villager.persistentDataContainer.set(restingKey, PersistentDataType.BYTE, 0)
    }

    private companion object {
        val FOOD_CROPS = setOf(Material.WHEAT, Material.CARROTS, Material.POTATOES, Material.BEETROOTS)
    }

    private fun isFood(item: ItemStack?): Boolean =
        item != null && item.type in setOf(Material.BREAD, Material.CARROT, Material.POTATO, Material.BEETROOT)
}
