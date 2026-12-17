# Doom RL – PPO med anpassad belöningsdesign i ViZDoom

Ett slutprojekt i **förstärkningsinlärning (reinforcement learning)** där en agent lär sig spela
ViZDooms scenario *Defend the Center* direkt från pixlar. Det är ingen regelbaserad styrning och
ingen språkmodell som fattar besluten: ett konvolutionellt neuralt nätverk (CNN) tolkar bildrutan,
och en PPO-policy (Proximal Policy Optimization, Stable-Baselines3) tränas från slumpmässigt
beteende med hjälp av belöningssignaler.

Projektets huvudsakliga bidrag är en **anpassad belöningsdesign** (reward shaping) som jämförs mot
ViZDooms inbyggda belöning i en kontrollerad ablation med flera slumpsäenden (seeds).

> **Kort om resultatet:** Från pixlar lär sig PPO-agenten att sikta och skjuta: i genomsnitt
> **14,7 dödade fiender per episod med 63 % träffsäkerhet** (anpassad belöning, 3 seeds) och
> **16,1 dödade med 63 % träffsäkerhet** (native belöning, 3 seeds) – jämfört med **1,5 dödade
> och 8,5 %** för en slumpmässig policy. Den träffsäkraste modellen (anpassad belöning, seed 1)
> når **18,1 dödade med 85 % träffsäkerhet** (flest dödade, 18,8, når native seed 2). Den anpassade belöningen ger alltså inte någon
> entydig genomsnittlig förbättring över native-belöningen i den här uppsättningen, men ändrar
> agentens beteende (färre slösade skott, högst träffsäkerhet) – se [Resultat](#3-resultat) och
> [Diskussion](#4-diskussion-och-begränsningar).

---

## Innehåll

1. [Bakgrund och teori](#1-bakgrund-och-teori)
2. [Metod](#2-metod)
3. [Resultat](#3-resultat)
4. [Diskussion och begränsningar](#4-diskussion-och-begränsningar)
5. [Reproduktion](#5-reproduktion)
6. [Projektstruktur](#6-projektstruktur)
7. [Referenser](#7-referenser)

---

## 1. Bakgrund och teori

### 1.1 Förstärkningsinlärning som Markov Decision Process

En agent interagerar med en miljö i diskreta tidssteg. Vid varje steg `t` observerar agenten ett
tillstånd `s_t` (här: en bildruta från spelet), väljer en handling `a_t` enligt sin policy
`π_θ(a_t | s_t)` och får en skalär belöning `r_t` samt nästa tillstånd `s_{t+1}`. Målet är att
hitta parametrarna `θ` som maximerar den förväntade diskonterade avkastningen

```
G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ...
```

Agenten vet inte i förväg vad som är bra eller dåligt – allt den lär sig kommer från
belöningarna. Det är denna slutna återkoppling (upplev → belöna → uppdatera policyn) som skiljer
förstärkningsinlärning från övervakad inlärning och från handskrivna regler.

### 1.2 Varför ViZDoom?

ViZDoom (Kempka m.fl., 2016) är den akademiska standardplattformen för AI-forskning på Doom. Den
bygger på id Softwares öppna Doom-källkod, kör i ett eget spelmotor-fönster och exponerar
spelbilden (pixlar), spelvariabler (hälsa, ammunition, antal dödade fiender, position, ...) och
en uppsättning knappar för en RL-agent. Plattformen har använts i en lång rad publikationer, bland
annat Lample & Chaplots (2017) arbete om att spela FPS-spel med djup förstärkningsinlärning, och
scenarierna *Defend the Center*, *Deadly Corridor* och *Health Gathering* är återkommande
benchmarks.

ViZDoom ger oss:

* **Råa pixlar** som observationsrum – agenten måste själv lära sig att se fiender, sikta och
  värdera ammunition.
* **Spelvariabler** som går att läsa av efter varje steg – de används för att beräkna vår
  anpassade belöning och för utvärderingsstatistik (antal dödade, träffsäkerhet, överlevnad).
* **En inbyggd belöning** som vi kan använda som baslinje i ablationen.

### 1.3 PPO – Proximal Policy Optimization

PPO (Schulman m.fl., 2017) är en *on-policy* actor-critic-algoritm. En kopia av den nuvarande
policyn, `π_θold`, samlar in en rollout med erfarenheter. Därefter uppdateras policyn `π_θ` i
flera epoker mot det klippta surrogatmålet

```
L^CLIP(θ) = E_t [ min( ρ_t(θ) Â_t ,  clip(ρ_t(θ), 1 − ε, 1 + ε) Â_t ) ]
```

där `ρ_t(θ) = π_θ(a_t | s_t) / π_θold(a_t | s_t)` är sannolikhetskvoten och `Â_t` är
fördelaktighetsestimatet (advantage). Klippningen gör att policyn inte kan förändras för mycket i
ett enda steg, vilket ger stabil träning utan att behöva andra ordningens optimering. Vi använder
*Generalized Advantage Estimation* (GAE, Schulman m.fl., 2016) med parametrarna `γ = 0.99` och
`λ = 0.95`, samt en värdefunktion `V_φ(s)` som tränas med MSE-förlust. Den fullständiga
förlusten är

```
L(θ, φ) = −L^CLIP(θ) + c_vf · L^VF(φ) − c_ent · H(π_θ)
```

Implementationen kommer från Stable-Baselines3 (Raffin m.fl., 2021).

### 1.4 Belöningsdesign och reward shaping

Belöningen är den enda kanalen genom vilken vi kan tala om för agenten vad som är önskvärt. En
*sparsam* belöning (t.ex. endast +1 per dödad fiende) ger korrekt mål men lite vägledning: agenten
måste av en slump råka sikta, skjuta och träffa innan den får någon signal alls. *Reward shaping*
lägger till täta, delvisa belöningar för beteenden som leder mot målet.

Ng, Harada & Russell (1999) visade att *potentialbaserad* shaping av formen
`F(s, a, s') = γΦ(s') − Φ(s)` inte ändrar vilka policies som är optimala. I praktiken är dock
shaping en avvägning: för starka hjälpbelöningar kan agenten lära sig att utnyttja dem istället för
att lösa uppgiften (*reward hacking*). Vår design utgår därför från tre principer:

1. **Huvudbelöningen är densamma som uppgiften** – +1 per dödad fiende, precis som ViZDooms
   inbyggda belöning.
2. **Hjälpbelöningarna är små och kausalt kopplade till målet** – skada som faktiskt delas ut,
   ammunition som faktiskt förbrukas och hälsa som faktiskt förloras.
3. **Alla komponenter loggas separat** per episod så att det går att granska vad agenten
   optimerar (se `reward_components` i `results/eval/*.json`).

---

## 2. Metod

### 2.1 Översikt

```
                 ┌──────────────────────────── ViZDoom (vizdoom.exe) ───────────────────────────┐
                 │  Defend the Center: agenten står i mitten av en cirkulär arena, fiender      │
                 │  dyker upp runt omkring och attackerar. 35 tics/s, 320×240 RGB, 26 patroner. │
                 └───────────────▲───────────────────────────────────────────┬───────────────────┘
                                 │ knappar (4 tics per beslut)               │ bildruta + spelvariabler
                                 │                                           ▼
                 ┌───────────────┴───────────────┐            ┌──────────────────────────────┐
                 │  PPO-policy (ActorCriticCnn)  │◄───────────│  Observation: beskär [40:,   │
                 │  NatureCNN → 256 features     │            │  4:-4], RGB, 100×156         │
                 │  actor (3 logits) + critic    │            │  (uint8, kanal-först)        │
                 └───────────────▲───────────────┘            └──────────────────────────────┘
                                 │ gradienter
                 ┌───────────────┴───────────────┐            ┌──────────────────────────────┐
                 │  PPO-uppdatering (SB3)        │◄───────────│  Anpassad belöning r_t från  │
                 │  GAE, klippt surrogatmål      │            │  ΔKILL, ΔDMAGECOUNT, ΔAMMO,  │
                 │  rollout 2×2048 steg          │            │  HP-förlust, död             │
                 └───────────────────────────────┘            └──────────────────────────────┘
```

### 2.2 Scenario: Defend the Center

Agenten står stilla i mitten av en cirkulär arena. Fiender dyker upp runt omkring och rör sig mot
agenten. Agenten har 26 patroner och en pistol; varje träffad fiende dör. När ammunitionen är slut
kan agenten inte längre försvara sig, och episoden slutar när agenten dör (eller efter 2100 tics =
60 sekunder). Uppgiften är alltså att **sikta och skjuta träffsäkert innan fienden hinner skada
agenten**.

*Inbyggd (native) belöning i scenariot:* `+1` per dödad fiende, `−1` när agenten dör.

### 2.3 Observationer och förbehandling

Varje beslut fattas var fjärde tic (`frame_skip = 4`, ca 0,114 s), dvs. 8,75 beslut per sekund.
Rå bildrutan är 240×320 RGB. Precis som i klassiska ViZDoom-uppsättningar (bl.a. Lample &
Chaplot, 2017) beskärs och skalas bilden:

| Steg | Detalj |
|---|---|
| Beskärning | 40 rader bort från toppen (taket), 4 pixlar bort från vänster och höger kant |
| Färg | RGB behålls (3 kanaler) |
| Skalning | `cv2.resize(..., INTER_AREA)` till 100×156 |
| Stapling | 1 bildruta (scenen kräver ingen rörelseinformation; en bildruta räcker) |
| Format | `uint8`, kanal-först `(3, 100, 156)` – Stable-Baselines3 normaliserar till `[0, 1]` |

Environmentn stöder även gråskala, godtyckliga beskärningar och staplade bildrutor – se
`configs/` och `doom_rl/env.py`. Det finns också ett `obs_mode: state` som ger en normaliserad
vektor av spelarens egna tillståndsvariabler (hälsa, ammunition, vinkel, ...). Den innehåller
dock inga fiendepositioner och är därför inte ett rättvist alternativ till pixlar i den här
uppgiften; experimenten i projektet använder uteslutande pixlar.

### 2.4 Handlingsutrymme

Agenten väljer vid varje beslut **exakt en** av tre knappar (klassiskt ViZDoom-upplägg):

| Index | Handling | Effekt |
|---|---|---|
| 0 | `turn_left` | roterar vänster under 4 tics |
| 1 | `turn_right` | roterar höger under 4 tics |
| 2 | `attack` | trycker av pistolen (om den är laddad) |

Att handlingarna är ömsesidigt uteslutande (man kan inte vrida och skjuta samtidigt) gör att
agenten måste lära sig växla mellan att leta, sikta och skjuta. Det finns även ett kombinerat
handlingsset (`action_set: combos`, 6 handlingar) för jämförelser.

### 2.5 Anpassad belöning (projektets kärna)

Efter varje steg läses ViZDooms spelvariabler av före och efter handlingen. Belöningen är en linjär
kombination av sex tolkbara komponenter:

```
r_t =   w_kill   · max(0, ΔKILLCOUNT_t)          (dödad fiende)
      + w_dmg    · max(0, ΔDAMAGECOUNT_t)        (utdelad skada, HP)
      − w_ammo   · max(0, −ΔSELECTED_WEAPON_AMMO_t)   (avlossade skott)
      − w_health · HP_förlust_t                  (förlorad hälsa, tak vid 100)
      − w_death  · 1[död i steg t]               (terminalstraff)
      + w_alive  · 1[levande i steg t]           (valfri överlevnadsbonus, 0 här)
```

| Komponent | Vikt | Motiv |
|---|---:|---|
| `kill` | 1,0 | Samma huvudsignal som i den inbyggda belöningen: +1 per dödad fiende. |
| `damage_dealt` | 0,02 | Tät belöning för varje HP skada som faktiskt delas ut (~+0,2 per träff). Ger gradient redan innan fienden dör och gör siktbeteendet lättare att lära sig. |
| `ammo` | 0,005 | Liten kostnad per avlossat skott (−0,13 totalt för alla 26 patroner). Uppmuntar till att inte slösa ammunition, men är för liten för att avskräcka från att skjuta. |
| `health_loss` | 0,01 | Straff för förlorad hälsa (−1,0 för en hel livmätare). Driver agenten att oskadliggöra fiender innan de hinner skada den. |
| `death` | 2,0 | Extra terminalstraff utöver den inbyggda dödsstraffet; gör att tidig död blir tydligt sämre än lång överlevnad. |
| `alive` | 0,0 | Avstängt; skulle belöna passivitet och är inte nödvändigt. |

**Varför just dessa vikter?** Skalan är vald så att en perfekt träff ger ungefär +1,0 (död) + 0,2
(skada) medan ett missat skott kostar 0,005. En agent som höjer sin träffsäkerhet från slumpens
~12 % till 60 % förbättrar sin avkastning med flera enheter per episod, medan en agent som slutar
skjuta förlorar alla död- och skadebelöningar. Belöningen är alltså tät nog att ge gradient tidigt
men fortfarande trogen mot uppgiften.

**Baslinje (native):** `r_t = +1 · ΔKILLCOUNT_t − 1 · 1[död]`, dvs. exakt ViZDooms inbyggda
belöning. Allt annat (observationer, nätverk, hyperparametrar, seeds) är identiskt i ablationen.

Samma ramverk innehåller även shapers för två andra scenarier:

* **Deadly Corridor** (`doom_rl/rewards.py: DeadlyCorridorShaper`): framsteg längs korridoren
  (`Δx`), dödande, skada, ammunition, hälsa och död. Framstegstermen är en signerad
  positionsdifferens, så att gå framåt och sedan tillbaka ger noll netto (ingen belöning för att
  stå och vicka).
* **Health Gathering** (`HealthGatheringShaper`): överlevnad, insamlade medicinkit och
  syras-kada.

### 2.6 Hyperparametrar

| Parameter | Värde | Kommentar |
|---|---:|---|
| Politiker / nätverk | `CnnPolicy` (NatureCNN) | 3 conv-lager → 256 features → actor (3 logits) + critic (1 värde) |
| Rollout | 2 miljöer × 2048 steg = 4096 | on-policy-data per uppdatering |
| Minibatchstorlek | 32 | 128 minibatcher per epok |
| Epoker per rollout | 3 | |
| Inlärningssteg | 200 000 | per träningskörning |
| Inlärningstakt | 1·10⁻⁴ | konstant |
| Diskontiering `γ` | 0,99 | |
| GAE `λ` | 0,95 | |
| Klippning `ε` | 0,2 | |
| Entropibonus | 0,0 | |
| Värdekoefficient | 0,5 | |
| Gradientklippning | 0,5 | |
| Seed | 1, 2, 3 (slutexperiment) | 42 i konfigurationsfilerna; ändras via `--seed` |

Hyperparametrarna följer beprövade inställningar för ViZDoom-scenarier med Stable-Baselines3
(stora rollouts, små minibatcher, låg inlärningstakt), vilket ger stabila uppdateringar utan
särskild hyperparametersökning.

### 2.7 Utvärderingsprotokoll

* **Deterministisk policy** (argmax över aktionslogits) i 30 episoder per modell, med delade
  slumpsäenden mellan alla policys (samma fiendesekvenser för rättvis jämförelse).
* **Primära mått** (oberoende av belöningsform): antal dödade fiender per episod, träffsäkerhet
  (träffade skott / avlossade skott), episodlängd (antal beslut) samt ViZDooms inbyggda
  avkastning.
* **Sekundära mått**: utdelad skada, mottagen skada, slutlig hälsa, slutlig ammunition,
  dödsfrekvens samt belöningskomponenternas medelvärde.
* **Baslinjer**: slumpmässig policy (uniformt val bland de tre handlingarna), PPO med native
  belöning och PPO med anpassad belöning.
* **Flera seeds**: båda belöningsbetingelserna tränas med tre oberoende slumpsäenden (1, 2, 3) och
  utvärderas på samma episodfrön, så att skillnader inte är en slumpens effekt.

### 2.8 Teknisk prestanda på Windows

ViZDoom 1.3 kör spelmotorn i en separat process (`vizdoom.exe`) och synkroniserar varje handling
över en meddelandekö. På Windows 11 utsätts den vilande motorprocessen för *EcoQoS* och en grov
timerupplösning (15,6 ms), vilket ger långa uppvakningsfördröjningar (uppmätta 15–125 ms) varje
gång agentens nätverk tänker mellan två handlingar. I värsta fall sjunker steghastigheten från
~2500 till ~150 steg/s.

`doom_rl/sysperf.py` löser detta utan att ändra spelets logik:

1. begär 1 ms timerupplösning för processen (`timeBeginPeriod`),
2. stänger av Windows strömstyrning (*power throttling / EcoQoS*) för både styr- och motorprocessen
   (`SetProcessInformation(ProcessPowerThrottling)`),
3. fäster styrande process, arbeterprocesser och `vizdoom.exe` på **disjunkta logiska
   processorkärnor**,
4. använder en egen lättvikts-`SubprocVecEnv` (`doom_rl/sb3_vec.py` + `doom_rl/worker.py`) vars
   arbetarprocesser inte importerar PyTorch/Stable-Baselines3.

På utvecklingsmaskinen (i5-13400F, 16 logiska kärnor) ökade ren miljösteghastighet från ~140 till
~1400–2700 miljö-steg/s med optimeringen. Allt är *best effort* och stängs av automatiskt på andra
operativsystem eller med `tune=False` / `--no-tune`.

---

## 3. Resultat

### 3.1 Experimentupplägg

Slutresultaten kommer från sex modeller: tre med anpassad belöning (`dtc_shaped_s1`–`s3`) och tre
med native belöning (`dtc_native_s1`–`s3`), tränade i 200 000 miljösteg vardera (200 704 steg med
PPO:s sista ofullständiga rollout inräknad). Allt utom belöningsfunktionen är identiskt mellan
betingelserna. Varje modell utvärderas deterministiskt (argmax) i 30 episoder på samma episodfrön
(seeds 12345–12374); slumpbaslinjen körs i 100 episoder. Alla sex träningar slutfördes utan fel
och gav `final_model.zip` samt `best_model.zip` (bästa utvärderingsresultat under träningen).

### 3.2 Inlärningskurvor

![Inlärningskurvor för anpassad och native belöning](results/plots/learning_curves.png)

*Figur 1. Glidande medelvärde (50 episoder) över tre seeds för anpassad belöning (blått) och
native belöning (orange). Linjen är medelvärdet över seeds, bandet visar ±1 standardavvikelse.
Observera att panelen "Episode reward" visar varje betingelses egen avkastning – de andra tre
panelerna (dödade, träffsäkerhet, episodlängd) är direkta uppgiftsmått och fullt jämförbara.*

Båda betingelserna lär sig samma sak, i nästan samma takt: från 1–2 dödade i början till 14–16
dödade per episod i slutet av träningen. Kurvorna är brusiga eftersom episoderna är korta och
belöningarna har stor varians, men de tre panelerna för uppgiftsmått visar en tydlig och samstämmig
uppgång. Den anpassade belöningen ligger mot slutet något högre i träningsavkastning,
träffsäkerhet och episodlängd, men har också bredare band – framför allt för att seed 3 lär sig
långsammare (se nedan).

Utvärderingscallbacken (10 episoder var 20 000:e steg, deterministisk policy) bekräftar bilden:
seed 1 med anpassad belöning går från 2,9 (20k) till 5,0 (40k) och 16,4 (60k) och stannar kring
16–19; seed 2 går från −3,0 (20k) till 6,9 (40k) och 17,0 (60k), med toppar på 18,2–18,4. Seed 3
med anpassad belöning når som mest 9,8 (100k) och slutar på 8,9. Motsvarande siffror för native är
mer jämna över seeds: seed 1 klättrar gradvis till 13,5, seed 2 når 16,6 redan vid 60k och slutar
på 17,2, och seed 3 pendlar mellan 7,0 och 17,0 och slutar på 13,0.

### 3.3 Slutlig utvärdering

![Jämförelse av slutlig utvärdering](results/plots/eval_comparison.png)

*Figur 2. Poolad utvärdering. För PPO är 90 episoder (3 modeller × 30 episoder) sammanslagna per
belöningsbetingelse; slumpbaslinjen är 100 episoder. Staplarna visar medelvärden.*

| Policy | Dödade fiender | Träffsäkerhet | Episodlängd (beslut) | Native-avkastning | Träningsavkastning (egen belöning) | Skott per episod | Utdelad skada | Mottagen skada | Dödsfrekvens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO, anpassad belöning (3 körn., 90 ep.) | 14,72 ± 6,05 | 62,9 % ± 23,8 % | 269,7 ± 101,0 | 13,72 ± 6,05 | 14,54 ± 7,26 | 24,0 ± 4,6 | 147,1 ± 62,5 | 108,2 ± 7,8 | 100 % |
| PPO, native belöning (3 körn., 90 ep.) | 16,07 ± 3,28 | 62,7 % ± 12,0 % | 268,8 ± 48,2 | 15,07 ± 3,28 | 15,07 ± 3,28 | 25,6 ± 1,5 | 161,0 ± 34,2 | 108,4 ± 7,9 | 100 % |
| Slumpmässig policy (1 körn., 100 ep.) | 1,47 ± 1,38 | 8,5 % ± 6,9 % | 85,0 ± 18,7 | 0,47 ± 1,38 | −1,31 ± 1,67 | 15,3 ± 3,9 | 14,9 ± 15,8 | 111,2 ± 10,0 | 100 % |

*Tabell 1. Poolad utvärdering (medelvärde ± standardavvikelse över alla episoder). Samma tabell
finns maskinellt i `results/eval/summary_table.md` och `.json`.*

Eftersom poolspridningen döljer skillnader mellan seeds visar Tabell 2 varje modell för sig:

| Modell | Belöning | Dödade | Träffsäkerhet | Episodlängd | Skott | Utdelad skada | Native-avkastning |
|---|---|---:|---:|---:|---:|---:|---:|
| `dtc_shaped_s1` | anpassad | 18,10 ± 5,90 | 85,1 % | 330,7 | 21,3 | 184,8 | 17,10 |
| `dtc_shaped_s2` | anpassad | 17,73 ± 3,31 | 71,5 % | 308,3 | 24,8 | 173,8 | 16,73 |
| `dtc_shaped_s3` | anpassad | 8,33 ± 1,68 | 32,2 % | 170,1 | 25,9 | 82,7 | 7,33 |
| `dtc_native_s1` | native | 15,70 ± 2,08 | 61,0 % | 260,1 | 25,7 | 160,3 | 14,70 |
| `dtc_native_s2` | native | 18,80 ± 2,77 | 74,2 % | 305,9 | 25,3 | 185,3 | 17,80 |
| `dtc_native_s3` | native | 13,70 ± 2,64 | 53,0 % | 240,3 | 25,8 | 137,3 | 12,70 |
| `random` | – | 1,47 ± 1,38 | 8,5 % | 85,0 | 15,3 | 14,9 | 0,47 |

*Tabell 2. Utvärdering per modell, 30 deterministiska episoder var. För anpassad belöning är
"native-avkastning" den inbyggda belöningen (+1 per dödad, −1 vid död) som modellen aldrig
tränades på.*

Tre observationer sticker ut:

1. **Inlärningen fungerar från pixlar.** Alla sex PPO-modeller är långt över slumpnivån. Den
   svagaste (anpassad seed 3) dödar 8,3 fiender per episod mot slumpens 1,5, och de starkaste
   ligger på 18–19 dödade med 72–85 % träffsäkerhet.
2. **Anpassad belöning är inte entydigt bättre i genomsnitt.** Poolat dödar native-modellerna
   16,07 mot 14,72 för anpassad belöning, medan träffsäkerheten är i stort sett identisk (62,9 %
   mot 62,7 %). Skillnaden drivs nästan helt av att anpassad seed 3 hamnade i ett sämre läge
   (8,33 dödade) medan native seed 3 lyckades bättre (13,70). I de två starka anpassade seedsen
   (s1, s2) är resultatet 18,10 respektive 17,73 dödade – i nivå med eller bättre än native
   (15,70, 18,80, 13,70).
3. **Belöningen förändrar beteendet.** Anpassad seed 1 avfyrar i genomsnitt bara 21,3 skott per
   episod och träffar 85,1 % av dem, medan alla native-modeller avfyrar i stort sett hela
   magasinet (25,3–25,8 skott) med 53–74 % träffsäkerhet. Ammunitionskostnaden och den täta
   skadebelöningen tycks alltså ha lärt modellen att vänta in bättre skottlägen och spara
   patroner – men utan att det gav lägre medelpoäng över alla seeds.

### 3.4 Belöningskomponenternas bidrag

För de anpassade modellerna loggas varje del av belöningen separat (medelvärde per episod i
utvärderingen):

| Modell | `kill` | `damage_dealt` | `ammo` | `health_loss` | `death` | Summa |
|---|---:|---:|---:|---:|---:|---:|
| `dtc_shaped_s1` | +18,10 | +3,70 | −0,11 | −1,00 | −2,00 | +18,69 |
| `dtc_shaped_s2` | +17,73 | +3,48 | −0,12 | −1,00 | −2,00 | +18,09 |
| `dtc_shaped_s3` | +8,33 | +1,65 | −0,13 | −1,00 | −2,00 | +6,86 |

*Tabell 3. Genomsnittliga belöningskomponenter per episod (30 episoder per modell).*

Dödandekomponenten är den dominerande positiva termen (83–84 % av den positiva signalen dödande +
skada). Den täta skadekomponenten bidrar med 1,65–3,70 per episod, vilket är cirka 20 % av
dödandebeloppet, medan ammunitions- och hälsokomponenterna är små. `health_loss` (−1,00) och
`death` (−2,00) är i praktiken nästan konstanter, eftersom varje episod slutar med att agenten dör
när patronerna eller tiden tar slut.
Det är värt att notera när resultatet tolkas: den anpassade belöningen skiljer sig i praktiken från
native-belöningen genom (a) skadebelöningen per HP, (b) ammunitionskostnaden och (c) en något
större konstant förlust för död och hälsotapp.

### 3.5 Inspelade videor

* [`results/videos/dtc_shaped_s1_agent.mp4`](results/videos/dtc_shaped_s1_agent.mp4) – anpassad
  belöning, seed 1, två episoder (uppspelning i 17,5 fps = 2× spelets 8,75 beslut/s).
* [`results/videos/dtc_native_s2_agent.mp4`](results/videos/dtc_native_s2_agent.mp4) – native
  belöning, seed 2, en episod.

I videorna syns hur agenten scannar arenan, stannar rotationen när en fiende hamnar i siktet,
avfyrar och sedan söker nästa mål. Overlayn visar antal dödade, hälsa och den senaste belöningen.

### 3.6 Övriga scenarier

Kodbasen stöder även *Deadly Corridor* (navigering, strid, medicinkit) och *Health Gathering*
(överlevnad och insamling) med egna belöningsshapers och konfigurationsfiler. Dessa har
smoke-testats och ingår i enhetstesterna, men den slutliga fler-seed-utvärderingen i den här
rapporten gäller enbart *Defend the Center*; resultat för övriga scenarier är framtida arbete.

---

## 4. Diskussion och begränsningar

### 4.1 Vad agenten har lärt sig

Agenten har utan handskrivna regler lärt sig en fungerande sikta-och-skjut-policy från råa
pixlar: från slumpens 1,5 dödade och 8,5 % träffsäkerhet till 15–16 dödade och omkring 63 %
träffsäkerhet i genomsnitt, med upp till 18,8 dödade och 85 % träffsäkerhet för enskilda modeller.
Eftersom en träff räcker för att fälla en fiende och magasinet rymmer 26 patroner innebär 18
dödade att agenten träffar nästan varje skott den avfyrar innan den dödas. Det är en genuin
inlärningsprestation: policyn är resultatet av PPO-uppdateringar mot belöningssignalen, och
samma nätverk och hyperparametrar fungerar för båda belöningsformerna.

Slumpbaslinjen är låg (1,47 dödade) eftersom en uniform policy bara väljer `attack` en tredjedel
av stegen, sällan vrider sig mot fiender och dör tidigt. Det gör att kontrasten mot PPO blir stor,
men säger inget om hur svår uppgiften är för en målinriktad men icke-lärande strategi; en enkel
"snurra och skjut"-heuristik skulle ligga högre än slumpen. PPO-modellerna är ändå klart över alla
sådana triviala strategier i träffsäkerhet och antal dödade.

### 4.2 Blev den anpassade belöningen bättre än native?

**Inte entydigt.** I den här studien gav native-belöningen (+1 per dödad, −1 vid död) i genomsnitt
16,07 dödade mot 14,72 för den anpassade belöningen, med identisk träffsäkerhet (62,7 % mot
62,9 %). Inlärningskurvorna i Figur 1 är också påfallande lika. Det finns flera rimliga
förklaringar:

* **Native-belöningen är inte särskilt sparsam i praktiken.** I *Defend the Center* inträffar
  dödande ofta (var 10–20:e beslut), så PPO får en tät och lågbrusig signal redan utan shaping.
  När grundsignalen redan är stark blir marginalnyttan av ytterligare täta komponenter liten.
* **De tillagda komponenterna är små eller konstanta.** Skadebelöningen motsvarar cirka 20 % av
  dödandebeloppet, ammunitionsstraffet är under 0,15 per episod, och `health_loss`/`death` är
  nästan samma värde i varje episod. Den anpassade belöningen skiljer sig därför mindre från
  native än tabellen över vikter kan antyda.
* **Få seeds och hög varians.** Med tre seeds per betingelse är en skillnad på 1,3 dödade per
  episod (poolad standardavvikelse ~3–6) inte statistiskt meningsfull. Anpassad seed 3 hamnade i
  ett sämre läge (8,33 dödade), medan seed 1 och 2 presterade i nivå med eller över native.
  Native-modellerna var jämnare (standardavvikelse 3,28 mot 6,05 dödade).

Det som däremot **tydligt** förändrades är *hur* agenten löser uppgiften. Anpassad seed 1 avfyrar
bara 21,3 skott per episod (85,1 % träff) och lämnar alltså patroner oanvända, medan
native-modellerna nästan alltid skjuter slut på magasinet (25,3–25,8 skott). Ammunitionskostnaden
och den täta skadebelöningen har alltså belönat en mer återhållsam och precis skjutstrategi. Att
den högsta träffsäkerheten (85,1 %) kommer från en anpassad modell är förenligt med
belöningsdesignen, men eftersom genomsnitten inte skiljer sig åt kan vi inte hävda att shaping
generellt är bättre – bara att den kan styra fram olika beteenden.

En naturlig fortsättning vore att isolera komponenterna i en ablationsstudie (t.ex. endast
`kill + damage_dealt`, endast `kill + ammo`, eller olika vikter) och att köra betydligt fler
seeds för att få statistisk styrka.

### 4.3 Begränsningar

* **Endast ett scenario i slututvärderingen.** *Defend the Center* är en förhållandevis enkel
  arena utan navigering. *Deadly Corridor* och *Health Gathering* finns implementerade men är
  inte utvärderade med flera seeds här.
* **Ett begränsat träningsbudget.** Varje modell tränades i 200 000 steg med en enda uppsättning
  hyperparametrar valda utifrån beprövade ViZDoom-inställningar; ingen systematisk sökning eller
  inlärningskurveschemaläggning användes. Flera modeller (t.ex. anpassad seed 3) föll tillbaka
  eller pendlade sent i träningen, vilket tyder på att längre träning eller KL-styrning
  (`target_kl`) och utvärdering över fler episoder kunde ge stabilare resultat.
* **Utvärderingen är deterministisk och relativt liten.** 30 episoder per modell ger en
  standardfel på omkring 0,4–1,1 dödade per modell; poolat över tre modeller blir osäkerheten
  fortfarande ett par tiondelar. Utvärderingscallbacken under träningen använde bara 10 episoder
  per punkt, vilket syns i de brusiga sprången (t.ex. 18,24 följt av 5,61 för anpassad seed 2).
* **Observationen är en enda bildruta i färg.** Inga staplade bildrutor eller återkoppling
  (LSTM/RecurrentPPO) användes, även om ramverket stöder frame stacking. En bildruta visar
  fiendens position men inte rörelseriktning; staplade bildrutor kunde hjälpa mot fiender som
  rör sig snabbt.
* **Alla episoder slutar i död.** När ammunitionen tar slut (eller tiden rinner ut) dör agenten
  förr eller senare, så dödsfrekvensen är 100 % för alla policys. Det gör dödsstraffet till en
  nästan konstant term och innebär att taket på 26 dödade (26 patroner) sätter den praktiska
  skalan.
* **Windows-specifik prestandaoptimering.** `sysperf.py` är utformat för Windows och gör inget
  på Linux/macOS (där den underliggande latensproblematiken inte är undersökt). Mätningarna av
  hastighetsökningen är gjorda på en specifik maskin (i5-13400F, Windows 11, ViZDoom 1.3.3) och
  kan variera med hårdvara och drivrutiner.

### 4.4 Etik och sammanhang

Spelet är ett våldsamt förstapersonsspel från 1993, men används här uteslutande som en välkänd
akademisk RL-benchmark i utbildningssyfte. Projektet innehåller ingen regelbaserad styrning och
ingen språkmodell i beslutsloopen; allt beteende kommer från den tränade policyn. Inga data eller
modeller publiceras externt.

### 4.5 Framtida arbete

* Fler seeds (≥ 10) och komponentablationer för att avgöra om – och i så fall vilka – delar av
  den anpassade belöningen som faktiskt hjälper.
* Potentialbaserad shaping (Ng m.fl., 1999) och jämförelse med `target_kl`, inlärningstaktsschema
  och annan rollout-storlek.
* Staplade bildrutor eller återkommande policy (LSTM) samt träning på *Deadly Corridor* och
  *Health Gathering* med samma protokoll.
* Saliency-kartor (t.ex. Grad-CAM) för att visualisera vilka delar av bildrutan policyn reagerar
  på när den siktar.
* Transfer learning: återanvända det tränade CNN:et som initialisering för svårare scenarier.

---

## 5. Reproduktion

### 5.1 Installation

Kräver Python 3.10+ (utvecklat och testat med Python 3.14.7 på Windows 11).

```powershell
# 1) Skapa och aktivera en virtuell miljö
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2) Installera beroenden
pip install -r requirements.txt

# 3) (Rekommenderat) Installera CUDA-byggd PyTorch för din GPU.
#    På Windows ger vanliga PyPI-paketet ofta CPU-only. Exempel för CUDA 12.8:
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

Utan GPU fungerar allt ändå: konfigurationerna använder `device: auto` och faller tillbaka på CPU
(långsammare träning). Se `requirements.txt` för exakta paketversioner.

### 5.2 Träna

```powershell
# Huvudmodell (anpassad belöning), 200 000 steg
python train.py --config configs/defend_the_center_shaped.yaml --run-name dtc_shaped_s1 --seed 1

# Baslinje med ViZDooms inbyggda belöning
python train.py --config configs/defend_the_center_native.yaml --run-name dtc_native_s1 --seed 1

# Flera körningar parallellt på en 16-kärnig maskin (olika --cpu-offset ger disjunkta kärnor)
python train.py --config configs/defend_the_center_shaped.yaml --run-name dtc_shaped_s2 --seed 2 --cpu-offset 5
python train.py --config configs/defend_the_center_shaped.yaml --run-name dtc_shaped_s3 --seed 3 --cpu-offset 10

# Fortsätt träna eller kör på CPU
python train.py --config configs/defend_the_center_shaped.yaml --resume results/runs/<run>/final_model.zip --timesteps 300000
python train.py --config configs/defend_the_center_shaped.yaml --device cpu
```

Varje körning skapar `results/runs/<run_name>/` med `config.yaml`, `metrics.csv`,
`episodes.csv`, TensorBoard-loggar (`tb/`), checkpoints, `best_model/best_model.zip` och
`final_model.zip`. Se alla flaggor med `python train.py --help`.

### 5.3 Utvärdera och spela in video

```powershell
# 30 deterministiska episoder + JSON
python evaluate.py --model results/runs/dtc_shaped_s1/final_model.zip --episodes 30 `
    --out results/eval/dtc_shaped_s1.json

# Spela in video från de två första episoderna
python evaluate.py --model results/runs/dtc_shaped_s1/final_model.zip --episodes 30 `
    --video results/videos/dtc_shaped_agent.mp4 --video-episodes 2

# Slumpmässig baslinje
python evaluate.py --random --config configs/defend_the_center_shaped.yaml --episodes 100 `
    --out results/eval/random.json
```

Vill du se agenten spela live i ett ViZDoom-fönster (realtidspacerat):

```powershell
python play.py --model results/runs/dtc_shaped_s1/final_model.zip --episodes 3
```

### 5.4 Diagram

```powershell
python plot_results.py learning `
    --conditions "Anpassad belöning=dtc_shaped_s1,dtc_shaped_s2,dtc_shaped_s3" `
                 "Native belöning=dtc_native_s1,dtc_native_s2,dtc_native_s3" `
    --out results/plots/learning_curves.png

python plot_results.py eval `
    --entries "PPO anpassad=results/eval/dtc_shaped_s1.json,results/eval/dtc_shaped_s2.json,results/eval/dtc_shaped_s3.json" `
              "PPO native=results/eval/dtc_native_s1.json,results/eval/dtc_native_s2.json,results/eval/dtc_native_s3.json" `
              "Slump=results/eval/random.json" `
    --out results/plots/eval_comparison.png
```

### 5.5 Tester

```powershell
python -m pytest tests -q
```

Testerna täcker belöningsshapers (inkl. kantfall som overkill-skada och ammunition före vapnet
plockas fram), konfigurationsvalidering, Gymnasium-API:et, determinism, beskärning/skalning,
vektoriserade miljöer och CPU-pinnningsplanen.

---

## 6. Projektstruktur

```
SlutProjekt/
├── configs/                        # YAML-konfigurationer för träningsexperiment
│   ├── defend_the_center_shaped.yaml     # huvudmodell: anpassad belöning
│   ├── defend_the_center_native.yaml     # baslinje: inbyggd belöning
│   ├── deadly_corridor_shaped.yaml / _native.yaml   # utökning: navigering + strid
│   └── health_gathering_shaped.yaml                 # utökning: överlevnad + medicinkit
├── doom_rl/
│   ├── config.py        # typade konfigurationer (dataklasser + YAML)
│   ├── rewards.py       # belöningsshapers + deltaberäkningar
│   ├── env.py           # Gymnasium-miljö runt ViZDoom
│   ├── worker.py        # lättvikts-arbetarprocess (utan torch/SB3)
│   ├── sb3_vec.py       # SubprocVecEnv-kompatibel vektoriserad miljö
│   ├── vec_env.py       # fabrik: vektoriserad miljö + prestandaplan
│   ├── sysperf.py       # Windows-prestanda (timer, EcoQoS, CPU-pinnning)
│   ├── callbacks.py     # CSV- och TensorBoard-loggning per episod
│   └── utils.py
├── scripts/
│   ├── run_experiments.ps1   # reproducerar alla körningar, utvärderingar och figurer
│   └── summarize_eval.py     # Markdown-tabell från utvärderings-JSON
├── tests/               # pytest-tester
├── train.py             # träna PPO
├── evaluate.py          # utvärdera modell / slump / video
├── play.py              # se agenten spela live
├── plot_results.py      # inlärningskurvor och utvärderingsdiagram
├── results/
│   ├── runs/            # per körning: modeller, loggar, CSV, TensorBoard
│   ├── eval/            # utvärderings-JSON
│   ├── plots/           # figurer (PNG)
│   └── videos/          # inspelade episoder (MP4)
├── requirements.txt
└── README.md
```

---

## 7. Referenser

* Kempka, M., Wydmuch, M., Runc, G., Toczek, G., & Jaśkowski, W. (2016). *ViZDoom: A Doom-based AI
  Research Platform for Visual Reinforcement Learning.* IEEE Conference on Computational
  Intelligence and Games (CIG).
* Lample, G., & Chaplot, D. S. (2017). *Playing FPS Games with Deep Reinforcement Learning.*
  AAAI Conference on Artificial Intelligence.
* Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy
  Optimization Algorithms.* arXiv:1707.06347.
* Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). *High-Dimensional
  Continuous Control Using Generalized Advantage Estimation.* ICLR.
* Ng, A. Y., Harada, D., & Russell, S. (1999). *Policy Invariance Under Reward Transformations:
  Theory and Application to Reward Shaping.* ICML.
* Mnih, V. m.fl. (2015). *Human-level control through deep reinforcement learning.* Nature,
  518(7540), 529–533.
* Raffin, A., Hill, A., Gleave, A., Kanervisto, A., Ernestus, M., & Dormann, N. (2021).
  *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR, 22(268), 1–8.
* Farama Foundation. *ViZDoom Documentation* (1.3.x). https://vizdoom.farama.org/
