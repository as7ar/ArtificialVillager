package io.github.asxar.artificialvillager

import org.bukkit.Material
import org.bukkit.World
import org.bukkit.block.Block
import org.bukkit.block.data.Ageable
import org.bukkit.entity.Monster
import org.bukkit.persistence.PersistentDataType
import org.bukkit.NamespacedKey
import org.bukkit.plugin.java.JavaPlugin
import org.bukkit.entity.memory.MemoryKey
import org.bukkit.entity.Villager
import kotlin.math.sqrt

class VillagerObserver(private val plugin: JavaPlugin, private val needsManager: VillagerNeedsManager) {
    private val personalityKeys = listOf(
        "brave", "cowardly", "social", "introverted",
        "industrious", "curious", "generous", "greedy"
    ).associateWith { NamespacedKey(plugin, "personality.$it") }

    private var cursor = 0

    fun collect(worlds: List<World>, limit: Int): List<VillagerObservation> {
        val villagers = worlds
            .flatMap { it.getEntitiesByClass(Villager::class.java) }
            .filter { it.isValid && !it.isDead }
            .sortedBy { it.uniqueId }
        if (villagers.isEmpty()) return emptyList()

        val start = cursor % villagers.size
        cursor = (start + limit) % villagers.size

        return List(minOf(limit, villagers.size)) { villagers[(start + it) % villagers.size] }
            .map { villager ->
                val location = villager.location
                val world = villager.world
                val x = location.blockX
                val y = location.blockY
                val z = location.blockZ
                val nearbyHostiles = world.getNearbyEntities(location, 12.0, 6.0, 12.0)
                    .filterIsInstance<Monster>()
                val protectedAtHome = isProtectedFrom(nearbyHostiles, villager)
                val hostiles = if (protectedAtHome) {
                    emptyList()
                } else {
                    nearbyHostiles.filter { it.hasLineOfSight(villager) }
                }
                val nearestHostile = hostiles.minByOrNull {
                    it.location.distanceSquared(location)
                }
                val threatDirection = nearestHostile?.let {
                    location.toVector().subtract(it.location.toVector()).setY(0.0).normalize()
                }
                val shelter = findShelter(villager)
                val foodSource = findFoodSource(villager)
                val safety = maxOf(
                    if (hostiles.isNotEmpty()) 1.0f else 0.0f,
                    ((4 - world.getBlockAt(x, y, z).lightLevel).coerceAtLeast(0) / 4.0).toFloat()
                ).coerceIn(0f, 1f)
                val others = world.getNearbyEntities(location, 16.0, 4.0, 16.0)
                    .filterIsInstance<Villager>()
                    .filter { it.uniqueId != villager.uniqueId }
                val nearbyVillagers = others.count { it.location.distanceSquared(location) <= 64.0 }
                val companion = others.minByOrNull { it.location.distanceSquared(location) }?.location
                val needs = needsManager.update(villager, nearbyVillagers, safety, hostiles.isNotEmpty())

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
                    shelterDx = shelter?.dx ?: 0.0,
                    shelterDz = shelter?.dz ?: 0.0,
                    shelterDistance = shelter?.distance ?: 0.0,
                    shelterScore = shelter?.score ?: 0.0,
                    shelterIsHome = shelter?.isHome ?: false,
                    foodAvailable = needsManager.hasFood(villager),
                    foodSourceAvailable = foodSource != null,
                    foodSourceDx = foodSource?.dx ?: 0.0,
                    foodSourceDz = foodSource?.dz ?: 0.0,
                    foodSourceDistance = foodSource?.distance ?: 0.0,
                    villagerAvailable = companion != null,
                    villagerDx = companion?.let { it.x - location.x } ?: 0.0,
                    villagerDz = companion?.let { it.z - location.z } ?: 0.0,
                    villagerDistance = companion?.distance(location) ?: 0.0,
                    needs = needs,
                    personality = loadPersonality(villager)
                )
            }
    }

    private fun loadPersonality(villager: Villager): VillagerPersonality {
        val container = villager.persistentDataContainer
        val random = java.util.Random(villager.uniqueId.mostSignificantBits xor villager.uniqueId.leastSignificantBits)
        val values = personalityKeys.mapValues { (_, key) ->
            container.get(key, PersistentDataType.FLOAT) ?: random.nextFloat().also {
                container.set(key, PersistentDataType.FLOAT, it)
            }
        }
        return VillagerPersonality(
            brave = values.getValue("brave"),
            cowardly = values.getValue("cowardly"),
            social = values.getValue("social"),
            introverted = values.getValue("introverted"),
            industrious = values.getValue("industrious"),
            curious = values.getValue("curious"),
            generous = values.getValue("generous"),
            greedy = values.getValue("greedy")
        )
    }

    private fun isProtectedFrom(hostiles: List<Monster>, villager: Villager): Boolean {
        if (hostiles.isEmpty()) return false

        val feet = villager.location.block
        val roof = feet.getRelative(0, 2, 0)
        val floor = feet.getRelative(0, -1, 0)
        val walls = listOf(
            feet.getRelative(1, 0, 0),
            feet.getRelative(-1, 0, 0),
            feet.getRelative(0, 0, 1),
            feet.getRelative(0, 0, -1)
        ).count { it.type.isSolid }

        if (!roof.type.isSolid || !floor.type.isSolid || walls < 3) return false

        return hostiles.none { it.hasLineOfSight(villager) }
    }

    private fun findFoodSource(villager: Villager): FoodSource? {
        val origin = villager.location
        val world = villager.world
        var best: FoodSource? = null
        for (x in origin.blockX - 12..origin.blockX + 12) {
            for (z in origin.blockZ - 12..origin.blockZ + 12) {
                if (!world.isChunkLoaded(x shr 4, z shr 4)) continue
                for (y in origin.blockY - 2..origin.blockY + 2) {
                    val block = world.getBlockAt(x, y, z)
                    val ageable = block.blockData as? Ageable ?: continue
                    if (ageable.age < ageable.maximumAge || block.type !in FOOD_CROPS) continue
                    val dx = x + 0.5 - origin.x
                    val dz = z + 0.5 - origin.z
                    val distance = sqrt(dx * dx + dz * dz)
                    if (best == null || distance < best.distance) best = FoodSource(dx, dz, distance)
                }
            }
        }
        return best
    }

    private data class FoodSource(val dx: Double, val dz: Double, val distance: Double)

    private companion object {
        val FOOD_CROPS = setOf(Material.WHEAT, Material.CARROTS, Material.POTATOES, Material.BEETROOTS)
    }

    private fun findShelter(villager: Villager): Shelter? {
        val origin = villager.location
        val world = villager.world
        val home = villager.getMemory(MemoryKey.HOME)

        if (home != null && home.world == world) {
            findShelterNear(
                villager = villager,
                center = home,
                radius = 2,
                horizontalStep = 1,
                verticalRange = 1,
                minimumDistance = 1.6,
                home = true
            )?.let { return it }
        }

        return findShelterNear(
            villager = villager,
            center = origin,
            radius = 12,
            horizontalStep = 4,
            verticalRange = 3,
            minimumDistance = 2.0,
            home = false
        )
    }

    private fun findShelterNear(
        villager: Villager,
        center: org.bukkit.Location,
        radius: Int,
        horizontalStep: Int,
        verticalRange: Int,
        minimumDistance: Double,
        home: Boolean
    ): Shelter? {
        val world = villager.world
        val origin = villager.location
        var best: Shelter? = null

        for (offsetX in -radius..radius step horizontalStep) {
            for (offsetZ in -radius..radius step horizontalStep) {
                val blockX = center.blockX + offsetX
                val blockZ = center.blockZ + offsetZ
                if (!world.isChunkLoaded(blockX shr 4, blockZ shr 4)) continue

                for (feetY in center.blockY - verticalRange..center.blockY + verticalRange) {
                    if (home && feetY != origin.blockY) continue

                    val feet = world.getBlockAt(blockX, feetY, blockZ)
                    val head = feet.getRelative(0, 1, 0)
                    val roof = feet.getRelative(0, 2, 0)
                    val floor = feet.getRelative(0, -1, 0)
                    val distanceX = blockX + 0.5 - origin.x
                    val distanceZ = blockZ + 0.5 - origin.z
                    val distance = sqrt(distanceX * distanceX + distanceZ * distanceZ)

                    if (distance < minimumDistance || distance > 16.0) continue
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

                    val score = feet.lightLevel + walls * 2.0 - distance * 0.25 + (if (home) 1000.0 else 0.0)
                    if (best == null || score > best.score) {
                        best = Shelter(distanceX, distanceZ, distance, score, home)
                    }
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
        val score: Double,
        val isHome: Boolean
    )
}
