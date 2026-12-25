package io.github.asxar.artificialvillager

import org.bukkit.Bukkit
import org.bukkit.ChatColor
import org.bukkit.Color
import org.bukkit.Location
import org.bukkit.entity.Display
import org.bukkit.entity.Player
import org.bukkit.entity.TextDisplay
import org.bukkit.entity.Villager
import org.bukkit.plugin.java.JavaPlugin
import java.util.Locale
import java.util.UUID

class VillagerDebugOverlay(
    private val plugin: JavaPlugin
) {
    private val displays = mutableMapOf<UUID, TextDisplay>()

    fun start() {
        if (!plugin.config.getBoolean("debug-overlay.enabled", true)) return

        val interval = plugin.config
            .getLong("debug-overlay.visibility-update-interval-ticks", 20L)
            .coerceAtLeast(1L)

        plugin.server.scheduler.runTaskTimer(plugin, Runnable(::refreshVisibility), interval, interval)
    }

    fun update(observation: VillagerObservation, decision: VillagerDecision) {
        if (!plugin.config.getBoolean("debug-overlay.enabled", true)) return
        if (!Bukkit.isPrimaryThread()) {
            error("Villager debug overlays must be updated on the server thread")
        }

        val villager = Bukkit.getEntity(observation.id) as? Villager ?: return
        if (!villager.isValid || villager.isDead) return

        val display = displays[observation.id]
            ?.takeIf { it.isValid }
            ?: createDisplay(villager)
            ?: return

        display.text = formatText(villager, observation, decision)
        refreshVisibility(display)
    }

    fun close() {
        displays.values.forEach { it.remove() }
        displays.clear()
    }

    private fun createDisplay(villager: Villager): TextDisplay? {
        val location = villager.location.clone().add(0.0, 2.25, 0.0)
        val display = villager.world.spawn(location, TextDisplay::class.java)

        display.isPersistent = false
        display.isInvulnerable = true
        display.isSilent = true
        display.setGravity(false)
        display.isVisibleByDefault = false
        display.billboard = Display.Billboard.CENTER
        display.isShadowed = true
        display.isSeeThrough = false
        display.lineWidth = 240
        display.viewRange = 1.5f
        display.backgroundColor = Color.fromARGB(160, 12, 16, 24)

        if (!villager.addPassenger(display)) {
            display.remove()
            return null
        }

        displays[villager.uniqueId] = display
        return display
    }

    private fun refreshVisibility() {
        val onlinePlayers = Bukkit.getOnlinePlayers()
        val iterator = displays.iterator()

        while (iterator.hasNext()) {
            val (villagerId, display) = iterator.next()
            if (!display.isValid || display.vehicle !is Villager) {
                display.remove()
                iterator.remove()
                continue
            }

            refreshVisibility(display, onlinePlayers)
        }
    }

    private fun refreshVisibility(display: TextDisplay) {
        refreshVisibility(display, Bukkit.getOnlinePlayers())
    }

    private fun refreshVisibility(display: TextDisplay, players: Collection<Player>) {
        players.forEach { player ->
            if (player.isOp) {
                player.showEntity(plugin, display)
            } else {
                player.hideEntity(plugin, display)
            }
        }
    }

    private fun formatText(
        villager: Villager,
        observation: VillagerObservation,
        decision: VillagerDecision
    ): String {
        val name = villager.customName ?: villager.profession.name
            .lowercase(Locale.ROOT)
            .replace('_', ' ')
            .replaceFirstChar { it.uppercase() }
        val needs = observation.needs
        val personality = observation.personality

        return buildString {
            appendLine("${ChatColor.GOLD}${ChatColor.BOLD}$name")
            appendLine("${ChatColor.DARK_GRAY}${observation.id.toString().take(8)}  ${ChatColor.GRAY}${villager.profession.name}")
            appendLine("${ChatColor.YELLOW}Action: ${ChatColor.WHITE}${decision.action} ${ChatColor.GRAY}(${percent(decision.confidence.toFloat())})")
            appendLine("${ChatColor.AQUA}Light: ${observation.currentLight}/15  ${ChatColor.RED}Threats: ${observation.nearbyHostiles}")
            appendLine("${ChatColor.GREEN}Needs")
            appendLine("Hunger ${value(needs.hunger)}  Energy ${value(needs.energy)}  Safety ${value(needs.safety)}")
            appendLine("Social ${value(needs.social)}  Wealth ${value(needs.wealth)}  Comfort ${value(needs.comfort)}")
            appendLine("${ChatColor.LIGHT_PURPLE}Personality")
            appendLine("Brave ${percent(personality.brave)}  Cowardly ${percent(personality.cowardly)}")
            appendLine("Social ${percent(personality.social)}  Introverted ${percent(personality.introverted)}")
            appendLine("Industrious ${percent(personality.industrious)}  Curious ${percent(personality.curious)}")
            appendLine("Generous ${percent(personality.generous)}  Greedy ${percent(personality.greedy)}")
            if (decision.shelterTarget) {
                append("${ChatColor.GREEN}Shelter: ${if (decision.homeTarget) "Home" else "Nearby shelter"}")
            }
        }.trimEnd()
    }

    private fun value(value: Float?): String = value?.let(::percent) ?: "N/A"

    private fun percent(value: Float): String =
        String.format(Locale.ROOT, "%.0f%%", value.coerceIn(0.0f, 1.0f) * 100.0f)
}
