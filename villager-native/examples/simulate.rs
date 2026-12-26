use anyhow::Result;
use rand::{Rng, SeedableRng, rngs::StdRng};
use serde_json::json;
use std::env;
use villager_native::{
    model::{Observation, SharedPolicy},
    neural::NeuralNetwork,
};

const VILLAGERS: usize = 64;
const ACTION_NAMES: [&str; 7] = [
    "observe",
    "seek_light",
    "retreat",
    "eat",
    "rest",
    "gather_food",
    "socialize",
];

struct Villager {
    generation: usize,
    health: f64,
    hunger: f32,
    energy: f32,
    social: f32,
    light: u8,
    hostile: bool,
    food: u32,
    crop: bool,
}

impl Villager {
    fn spawn(generation: usize, rng: &mut StdRng) -> Self {
        Self {
            generation,
            health: 20.0,
            hunger: rng.random_range(0.0..0.5),
            energy: rng.random_range(0.0..0.5),
            social: 1.0,
            light: rng.random_range(0..16),
            hostile: false,
            food: 0,
            crop: rng.random_bool(0.5),
        }
    }
}

fn main() -> Result<()> {
    let arguments = env::args().collect::<Vec<_>>();
    let random = arguments.iter().any(|argument| argument == "--random");
    let steps = arguments
        .get(1)
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(3000);
    let directory = env::temp_dir().join(format!("av-simulate-{}", std::process::id()));
    let network = NeuralNetwork::load_or_create(directory.join("model.bpk"))?;
    let mut policy = SharedPolicy::new(network);
    let mut rng = StdRng::seed_from_u64(7);
    let mut villagers = (0..VILLAGERS)
        .map(|_| Villager::spawn(0, &mut rng))
        .collect::<Vec<_>>();
    let mut deaths = Vec::new();
    let window = (steps / 10).max(1);
    let (mut died, mut hunger, mut energy, mut health, mut threatened) = (0, 0.0, 0.0, 0.0, 0);

    for step in 1..=steps {
        let observations = villagers
            .iter()
            .enumerate()
            .map(|(index, v)| {
                serde_json::from_value::<Observation>(json!({
                    "id": format!("{index}-{}", v.generation),
                    "world": "simulation", "x": 0.0, "y": 64.0, "z": 0.0,
                    "health": v.health, "currentLight": v.light,
                    "northLight": 15, "eastLight": v.light, "southLight": v.light, "westLight": v.light,
                    "nearbyHostiles": usize::from(v.hostile),
                    "threatDx": if v.hostile { 1.0 } else { 0.0 }, "threatDz": 0.0,
                    "isNight": v.light < 8,
                    "foodAvailable": v.food > 0,
                    "foodSourceAvailable": v.crop, "foodSourceDx": 2.0, "foodSourceDistance": 2.0,
                    "villagerAvailable": true, "villagerDx": 8.0, "villagerDistance": 8.0,
                    "needs": { "hunger": v.hunger, "energy": v.energy, "social": v.social }
                }))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let actions = if random {
            (0..VILLAGERS)
                .map(|_| ACTION_NAMES[rng.random_range(0..ACTION_NAMES.len())].to_string())
                .collect::<Vec<_>>()
        } else {
            policy
                .decide_batch(&observations, &deaths, &[])?
                .into_iter()
                .map(|decision| decision.action)
                .collect()
        };
        deaths.clear();

        for (index, (v, action)) in villagers.iter_mut().zip(actions).enumerate() {
            v.hunger = (v.hunger + 0.02).min(1.0);
            v.energy = (v.energy + 0.015).min(1.0);
            v.social = (v.social + 0.05).min(1.0);
            match action.as_str() {
                "eat" if v.food > 0 => {
                    v.food -= 1;
                    v.hunger = (v.hunger - 0.65).max(0.0);
                }
                "rest" => v.energy = (v.energy - 0.12).max(0.0),
                "gather_food" if v.crop => {
                    v.food += 1;
                    v.crop = false;
                }
                "seek_light" if v.light <= 3 => v.light = 15,
                "retreat" => v.hostile = false,
                "socialize" => v.social = 0.0,
                _ => {}
            }
            if v.hostile {
                v.health -= 4.0;
            }
            if v.hunger >= 1.0 {
                v.health -= 1.0;
            } else if !v.hostile {
                v.health = (v.health + 0.5).min(20.0);
            }
            v.hostile |= rng.random_bool(0.05);
            v.crop |= rng.random_bool(0.2);
            if rng.random_bool(0.05) {
                v.light = rng.random_range(0..16);
            }
            hunger += v.hunger as f64;
            energy += v.energy as f64;
            health += v.health.max(0.0);
            threatened += usize::from(v.hostile);
            if v.health > 0.0 {
                continue;
            }
            died += 1;
            deaths.push(format!("{index}-{}", v.generation));
            *v = Villager::spawn(v.generation + 1, &mut rng);
        }

        if step % window != 0 {
            continue;
        }
        let samples = (window * VILLAGERS) as f64;
        println!(
            "step {step:>6} deaths/1k {:>7.3} hunger {:.3} energy {:.3} health {:.2} threatened {:.3}",
            died as f64 * 1000.0 / samples,
            hunger / samples,
            energy / samples,
            health / samples,
            threatened as f64 / samples
        );
        (died, hunger, energy, health, threatened) = (0, 0.0, 0.0, 0.0, 0);
    }

    std::fs::remove_dir_all(directory)?;
    Ok(())
}
