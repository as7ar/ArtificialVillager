package io.github.asxar.artificialvillager

import java.util.UUID

data class VillagerObservation(
    val id: UUID,
    val world: String,
    val x: Double,
    val y: Double,
    val z: Double,
    val health: Double,
    val currentLight: Int,
    val northLight: Int,
    val eastLight: Int,
    val southLight: Int,
    val westLight: Int,
    val nearbyHostiles: Int,
    val threatDx: Double,
    val threatDz: Double,
    val isNight: Boolean
)

data class VillagerDecision(
    val id: UUID,
    val action: String,
    val confidence: Double,
    val dx: Double = 0.0,
    val dz: Double = 0.0,
    val reason: String = ""
)
