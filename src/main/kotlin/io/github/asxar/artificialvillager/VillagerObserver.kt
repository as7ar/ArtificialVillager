package io.github.asxar.artificialvillager

import org.bukkit.Material
import org.bukkit.World
import org.bukkit.block.Block
import org.bukkit.entity.Monster
import org.bukkit.entity.Villager
import kotlin.math.sqrt

class VillagerObserver {
    fun collect(worlds: List<World>, limit: Int): List<VillagerObservation> {
        return worlds.asSequence()
            .flatMap { it.getEntitiesByClass(Villager::class.java).asSequence() }
            .filter { it.isValid && !it.isDead }
            .take(limit)
            .map { villager ->
                val location = villager.location
                val world = villager.world
                val x = location.blockX
                val y = location.blockY
                val z = location.blockZ
                val hostiles = world.getNearbyEntities(location, 12.0, 6.0, 12.0)
                    .filterIsInstance<Monster>()
                val nearestHostile = hostiles.minByOrNull {
                    it.location.distanceSquared(location)
                }
                val threatDirection = nearestHostile?.let {
                    location.toVector().subtract(it.location.toVector()).setY(0.0).normalize()
                }
                val shelter = findShelter(villager)

                VillagerObservation(
                    id = villager.uniqueId,
                    world = world.name,
                    x = location.x,
                    y = location.y,
                    z = location.z,
                    health = villager.health,
                    currentLight = world.getBlockAt(x, y, z).lightLevel.toInt(),
                    northLight = lightAt(world.getBlockAt(x, y, z - 4)),
                    eastLight = lightAt(world.getBlockAt(x + 4, y, z)),
                    southLight = lightAt(world.getBlockAt(x, y, z + 4)),
                    westLight = lightAt(world.getBlockAt(x - 4, y, z)),
                    nearbyHostiles = hostiles.size,
                    threatDx = threatDirection?.x ?: 0.0,
                    threatDz = threatDirection?.z ?: 0.0,
                    isNight = world.time in 13_000L..23_000L,
                    shelterDx = shelter?.first ?: 0.0,
                    shelterDz = shelter?.second ?: 0.0,
                    shelterDistance = shelter?.third ?: 0.0,
                    shelterScore = shelter?.fourth ?: 0.0
                )
            }
            .toList()
    }

    private fun findShelter(villager: Villager): Shelter? {
        val origin = villager.location
        val world = villager.world
        var best: Shelter? = null

        for (offsetX in -12..12 step 4) {
            for (offsetZ in -12..12 step 4) {
                val blockX = origin.blockX + offsetX
                val blockZ = origin.blockZ + offsetZ
                val feetY = world.getHighestBlockYAt(blockX, blockZ) + 1
                val feet = world.getBlockAt(blockX, feetY, blockZ)
                val head = feet.getRelative(0, 1, 0)
                val roof = feet.getRelative(0, 2, 0)
                val floor = feet.getRelative(0, -1, 0)
                val distanceX = blockX + 0.5 - origin.x
                val distanceZ = blockZ + 0.5 - origin.z
                val distance = sqrt(distanceX * distanceX + distanceZ * distanceZ)

                if (distance < 2.0 || distance > 16.0) continue
                if (!feet.isPassable || !head.isPassable || !roof.type.isSolid || !floor.type.isSolid) continue
                if (feet.isLiquid || feet.lightLevel < 8) continue

                val walls = listOf(
                    feet.getRelative(1, 0, 0),
                    feet.getRelative(-1, 0, 0),
                    feet.getRelative(0, 0, 1),
                    feet.getRelative(0, 0, -1)
                ).count { it.type.isSolid }
                if (walls < 2) continue

                val hostileNearby = world.getNearbyEntities(feet.location, 8.0, 5.0, 8.0)
                    .any { it is Monster }
                if (hostileNearby) continue

                val score = feet.lightLevel + walls * 2.0 - distance * 0.25
                if (best == null || score > best.score) {
                    best = Shelter(distanceX, distanceZ, distance, score)
                }
            }
        }

        return best
    }

    private fun lightAt(block: Block): Int {
        val sample = block.getRelative(0, 1, 0)
        return if (sample.type == Material.AIR) sample.lightLevel.toInt() else block.lightLevel.toInt()
    }

    private data class Shelter(
        val dx: Double,
        val dz: Double,
        val distance: Double,
        val score: Double
    )
}
