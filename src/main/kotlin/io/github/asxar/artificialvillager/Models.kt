package io.github.asxar.artificialvillager

import java.util.UUID

data class VillagerNeeds(
    val hunger: Float? = null,
    val energy: Float? = null,
    val safety: Float? = null,
    val social: Float? = null,
    val wealth: Float? = null,
    val comfort: Float? = null
)

data class VillagerPersonality(
    val brave: Float,
    val cowardly: Float,
    val social: Float,
    val introverted: Float,
    val industrious: Float,
    val curious: Float,
    val generous: Float,
    val greedy: Float
)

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
    val isNight: Boolean,
    val shelterDx: Double,
    val shelterDz: Double,
    val shelterDistance: Double,
    val shelterScore: Double,
    val shelterIsHome: Boolean,
    val foodAvailable: Boolean,
    val foodSourceAvailable: Boolean,
    val foodSourceDx: Double,
    val foodSourceDz: Double,
    val foodSourceDistance: Double,
    val villagerAvailable: Boolean,
    val villagerDx: Double,
    val villagerDz: Double,
    val villagerDistance: Double,
    val needs: VillagerNeeds,
    val personality: VillagerPersonality
)

data class VillagerDecision(
    val id: UUID,
    val action: String,
    val confidence: Double,
    val actionIndex: Int = 0,
    val logProbability: Float = 0f,
    val valueEstimate: Float = 0f,
    val dx: Double = 0.0,
    val dz: Double = 0.0,
    val reason: String = "",
    val shelterTarget: Boolean = false,
    val targetDistance: Double = 0.0,
    val homeTarget: Boolean = false,
    val foodTarget: Boolean = false
)
