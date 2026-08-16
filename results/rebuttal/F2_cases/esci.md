# F2 — generated query case studies: esci

Base = `Qwen/Qwen3-4B-Instruct-2507` zero-shot on the same prompt. Ranks are the target's global rank in the full catalogue, lower is better. Contexts are truncated for reading.

## Surface form: what training changed about how the queries are written

| arm | queries using the catalogue's `|` field separator | mean words | parse rate |
|---|---|---|---|
| base per-intent (zero-shot) | 0.0% | 48.5 | 0.988 |
| INTENT-Q | 0.0% | 13.6 | 0.988 |

## exact

(166 of 400 sampled rows improve under INTENT-Q; 74 get worse.)

### exact #1 — **win** (target rank 2 → 1)

```
search query: argyle sweater set
```

- **target**: Benito & Benita | Benito & Benita Boys Argyle Sweater V-Neck Shirt Collar Cotton Plaid Pullover School Uniforms Navy/Red 7-8Y, Golf Knickers | GolfKnickers Argyle Sweater Vest and 3 Sock Set: Mens - Pullover Golf Vest - Khaki/Navy/Orange - XXL, COOFANDY | COOFANDY Mens Casual Slim Fit V-Neck Rhombus Business Knitwear Sweater Vest,Large,Black
- **base zero-shot query** (rank 2): Argyle pattern sweater set featuring two coordinating sweaters in a classic checked design, available in medium and large sizes, made from 100% cotton, in solid colors like red, blue, and black, designed for casual wear, brand: H&M
- **INTENT-Q query** (rank 1): Argyle sweater set

### exact #2 — **win** (target rank 3 → 1)

```
search query: tmobile pay as you go phones
```

- **target**: T-Mobile | T-Mobile Sparq Prepaid Phone (T-Mobile), Samsung Electronics | Samsung Galaxy Exhibit 4G (T-Mobile),  t679, T-Mobile | T-Mobile Prism II Prepaid Phone (T-Mobile)
- **base zero-shot query** (rank 3): TMobile Pay As You Go smartphone, a prepaid mobile phone from T-Mobile, designed for users without a contract, featuring no long-term commitment, unlimited talk, text, and data plans, available in various colors and models including the T-Mobile G2, G3, and G4, compatible with U.S. networks, with standard 16GB or 32GB storage, and built with durable plastic and metal components.
- **INTENT-Q query** (rank 1): T-Mobile Pay as You Go phones

### exact #3 — **failure case** (target rank 1 → 205594)

```
search query: boxers with passport pocket
```

- **target**: Stashitware | Stashitware Large Black Mens Secret Pocket Underwear, Boxer Brief,, SCOTTeVEST | SCOTTeVEST Men's Boxer Underwear | 2 Concealed Pockets | Anti-Pickpocket Black, Smuggling Duds | Smuggling Duds Men's Stash Boxer Brief Shorts - Pickpocket Proof Travel Secret Pocket Underwear Abstract Medium
- **base zero-shot query** (rank 1): Men's cotton boxers with a built-in passport pocket, featuring a secure, hidden zippered compartment for passport storage, made from 90% cotton and 10% spandex, available in medium and large sizes, designed for everyday wear with discreet, functional organization.
- **INTENT-Q query** (rank 205594): *(unparseable)*

## substitute

(213 of 400 sampled rows improve under INTENT-Q; 158 get worse.)

### substitute #1 — **win** (target rank 33 → 1)

```
search query: 1/2gallon water bottle without straw
```

- **target**: BUBBA BRANDS | bubba Trailblazer Vacuum-Insulated Stainless Steel Water Bottle, 40 oz., Very Berry Blue, SOXCOXO | SOXCOXO Half Gallon 64oz Water Bottle With Straw Lid Strap and Holder Bpa free Leakproof Great For Kids Women Man Large Water Jug For School Sports Gym Running Fitness Outdoor(Pink), Giotto | Giotto Large Half Gallon/64oz Motivational Water Bottle with Time Marker & Straw,Leakproof Tritan BPA Free Water Jug-Green/Purple Gradient
- **base zero-shot query** (rank 33): 20 oz stainless steel water bottle with lid, no straw, featuring a leak-proof seal and BPA-free construction, ideal for daily hydration. Made from food-grade stainless steel and insulated to keep drinks cold for up to 24 hours. Available in matte black finish, compatible with all standard bottle openers and reusable caps. Brand: HydroPure.
- **INTENT-Q query** (rank 1): 1/2 gallon water bottle without straw

### substitute #2 — **win** (target rank 2 → 1)

```
search query: baby doll black adora
```

- **target**: Adora | Adora Toddler Doll Woof! Boy Doll with Puppy Print Onesie, bib and Cap, Adora | Adora Realistic Baby Doll Happy Birthday, Baby Toddler Doll - 20 inch, Soft CuddleMe Vinyl, Sandy Blonde Hair, Blue Eyes, Adora | Adora Playtime Dot 13 inch Baby Doll with spotty sleeper, hat and Bottle White/Pink
- **base zero-shot query** (rank 2): Adora Baby Doll in Midnight Blue, 18-inch soft vinyl figure with embroidered details, non-toxic materials, and realistic facial features. Designed for play and sensory development, compatible with standard doll accessories. Slightly different color from black, but maintains the same style, size, and play functionality.
- **INTENT-Q query** (rank 1): Baby Doll Black Adora

### substitute #3 — **failure case** (target rank 34854 → 98359)

```
search query: fore stick
```

- **target**: Roku | Roku Premiere | HD/4K/HDR Streaming Media Player, Simple Remote and Premium HDMI Cable, Black, Roku | Roku Premiere | HD/4K/HDR Streaming Media Player with Simple Remote and Premium HDMI Cable, Black (Renewed), Roku | Roku Express | HD Streaming Media Player with High Speed HDMI Cable and Simple Remote
- **base zero-shot query** (rank 34854): Bic 3000 Fore Stick, a durable, lightweight carbon fiber fishing rod with a 7'6" length and 5.5 lb test, designed for beginners and light-duty freshwater use. Features a smooth, ergonomic grip and a balanced action for casting and reeling. Compatible with standard spinning reels and light lures. Available in natural graphite finish with a matte black handle.
- **INTENT-Q query** (rank 98359): Fore Stick

## complement

(246 of 400 sampled rows improve under INTENT-Q; 135 get worse.)

### complement #1 — **win** (target rank 270 → 1)

```
search query: tmobile pay as you go phones
```

- **target**: T-Mobile | T-Mobile Prepaid Complete SIM Starter Kit Package May Vary
- **base zero-shot query** (rank 270): TMobile Pay As You Go Phone Case - Shock-absorbing, slim-fit, anti-slip silicone case with built-in screen protector and magnetic charging port compatibility for TMobile Pay As You Go smartphones, available in black, white, and blue; fits all 5G models including the TMobile Galaxy Z Flip and Pixel 7a.
- **INTENT-Q query** (rank 1): TMobile Pay As You Go Phone Companion Plan Add-On

### complement #2 — **win** (target rank 75162 → 1)

```
search query: under a white sky: the nature of the future
```

- **target**: nan | Summary and Analysis of Under a White Sky: The Nature of the Future By Elizabeth Kolbert
- **base zero-shot query** (rank 75162): White Sky Solar Viewing Lens Set - 3-pack of UV-protected, anti-reflective lenses designed for clear observation of solar phenomena; made with tempered glass and coated with solar-safe optical film; compatible with all White Sky solar viewing devices; includes 1.5x magnification and 100% polarization filter; ideal for eclipse viewing and sunspot observation; brand: White Sky Observations
- **INTENT-Q query** (rank 1): Under a White Sky: The Nature of the Future

### complement #3 — **failure case** (target rank 10 → 205594)

```
search query: tiny cute t rex necklace
```

- **target**: Controse | Controse Dinosaur Necklace Mini T-Rex Skull Pendant 316L Stainless Steel
- **base zero-shot query** (rank 10): Cute mini t-rex keychain, made of durable plastic with a soft, rounded design and tiny fossil-inspired details, measures 2.5 inches in length, compatible with any necklace or keyring, available in multiple pastel colors, designed to pair with t-rex necklaces as a fun, playful accessory for kids or collectors.
- **INTENT-Q query** (rank 205594): *(unparseable)*

