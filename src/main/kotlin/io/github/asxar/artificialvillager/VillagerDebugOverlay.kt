package io.github.asxar.artificialvillager

import net.kyori.adventure.text.minimessage.MiniMessage
import net.kyori.adventure.text.minimessage.tag.resolver.Placeholder
import org.bukkit.Bukkit
import org.bukkit.Color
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
    private val miniMessage = MiniMessage.miniMessage()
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

        display.text(formatText(villager, observation, decision))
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
            val (_, display) = iterator.next()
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
    ) = miniMessage.deserialize(
        """
        <gold><bold><name></bold></gold>
        <dark_gray><uuid></dark_gray>  <gray><profession></gray>
        <yellow>Action: <white><action></white> <gray>(<confidence>)</gray>
        <aqua>Light: <light>/15  <red>Threats: <threats>
        <green>Needs</green>
        Hunger <value_hunger>  Energy <value_energy>  Safety <value_safety>
        Social <value_social>  Wealth <value_wealth>  Comfort <value_comfort>
        <light_purple>Personality</light_purple>
        Brave <brave>  Cowardly <cowardly>
        Social <personality_social>  Introverted <introverted>
        Industrious <industrious>  Curious <curious>
        Generous <generous>  Greedy <greedy>
        """.trimIndent() + if (decision.shelterTarget) {
            "\n<green>Shelter: <shelter>"
        } else {
            ""
        },
        Placeholder.unparsed("name", villager.customName ?: villager.profession.name
            .lowercase(Locale.ROOT)
            .replace('_', ' ')
            .replaceFirstChar { it.uppercase() }),
        Placeholder.unparsed("uuid", observation.id.toString().take(8)),
        Placeholder.unparsed("profession", villager.profession.name),
        Placeholder.unparsed("action", decision.action),
        Placeholder.unparsed("confidence", percent(decision.confidence.toFloat())),
        Placeholder.unparsed("light", observation.currentLight.toString()),
        Placeholder.unparsed("threats", observation.nearbyHostiles.toString()),
        Placeholder.unparsed("value_hunger", value(observation.needs.hunger)),
        Placeholder.unparsed("value_energy", value(observation.needs.energy)),
        Placeholder.unparsed("value_safety", value(observation.needs.safety)),
        Placeholder.unparsed("value_social", value(observation.needs.social)),
        Placeholder.unparsed("value_wealth", value(observation.needs.wealth)),
        Placeholder.unparsed("value_comfort", value(observation.needs.comfort)),
        Placeholder.unparsed("brave", percent(observation.personality.brave)),
        Placeholder.unparsed("cowardly", percent(observation.personality.cowardly)),
        Placeholder.unparsed("personality_social", percent(observation.personality.social)),
        Placeholder.unparsed("introverted", percent(observation.personality.introverted)),
        Placeholder.unparsed("industrious", percent(observation.personality.industrious)),
        Placeholder.unparsed("curious", percent(observation.personality.curious)),
        Placeholder.unparsed("generous", percent(observation.personality.generous)),
        Placeholder.unparsed("greedy", percent(observation.personality.greedy)),
        Placeholder.unparsed("shelter", if (decision.homeTarget) "Home" else "Nearby shelter")
    )

    private fun value(value: Float?): String = value?.let(::percent) ?: "N/A"

    private fun percent(value: Float): String =
        String.format(Locale.ROOT, "%.0f%%", value.coerceIn(0.0f, 1.0f) * 100.0f)
}
