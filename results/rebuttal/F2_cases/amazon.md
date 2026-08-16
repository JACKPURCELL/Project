# F2 — generated query case studies: amazon

Base = `Qwen/Qwen3-4B-Instruct-2507` zero-shot on the same prompt. Ranks are the target's global rank in the full catalogue, lower is better. Contexts are truncated for reading.

## Surface form: what training changed about how the queries are written

| arm | queries using the catalogue's `|` field separator | mean words | parse rate |
|---|---|---|---|
| base per-intent (zero-shot) | 36.9% | 43.5 | 0.998 |
| INTENT-Q | 73.0% | 25.2 | 1.000 |

## personalized

(285 of 512 sampled rows improve under INTENT-Q; 222 get worse.)

### personalized #1 — **win** (target rank 131 → 1)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Oils | JASON | Jason Skin Oil, Extra Strength Vitamin E 32,000 IU, Targeted Solution,
- Face Moisturizers | InstaNatural | InstaNatural Vitamin C Moisturizer for Face, Daily Moisturizer for Ant
- Scrubs | Sukin | Sukin Super Greens Detoxifying Facial Scrub, 4.23 FL. Oz.
- Nail Polish | essie | essie Nail Polish, Glossy Shine Finish, A List, 0.46 fl. oz.
- Hair Regrowth Treatments | Tropic Isle Living | Tropic Isle Living Jamaican Black Castor Oil Glass Bottle (4 oz)
- Nail Polish | essie | Essie Essie Base Coat/base Grow Stronger 0.46 Oz, 0.46 Oz

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Nail Polish | essie | essie Nail Polish, Glossy Shine Finish, A List, 0.46 fl. oz.
- Hair Regrowth Treatments | Tropic Isle Living | Tropic Isle Living Jamaican Black Castor Oil Glass Bottle (4 oz)
- Nail Polish | essie | Essie Essie Base Coat/base Grow Stronger 0.46 Oz, 0.46 Oz

[TRENDING CONTEXT]
Product types selling heavily
… (truncated)
```

- **target**: Nail Polish | essie | essie Grow Stronger Base Coat Nail Polish, 0.46 Ounce
- **base zero-shot query** (rank 131): Essie Nail Polish, Glossy Shine Finish, A List, 0.46 fl. oz, high-build, long-wear formula with a shiny, reflective finish, designed for daily wear and color intensity, suitable for manicures and nail art applications
- **INTENT-Q query** (rank 1): Nail Polish with Glossy Shine Finish and Base Coat featuring Essie brand, specifically products in the A List and Grow Stronger lines, formulated with nourishing oils and strengthening agents for durable, long-wear nail care

### personalized #2 — **win** (target rank 5 → 1)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Shaving Brushes | Wet Shaving Products | Silvertip Badger Shaving Brush High Density WSP "Prince"
- Razor & Brush Stands | Omega | Omega 172 Chrome Shaving Brush Stand
- Replacement Heads | PHILIPS | Philips Norelco HQ8 Dual Precision Replacement Heads
- Serums | Olay | Olay Regenerist Daily Regenerating Serum - 1.7 fl oz
- Replacement Heads | PHILIPS | Philips Norelco HQ8 Dual Precision Replacement Heads (Pack of 2)

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Replacement Heads | PHILIPS | Philips Norelco HQ8 Dual Precision Replacement Heads
- Serums | Olay | Olay Regenerist Daily Regenerating Serum - 1.7 fl oz
- Replacement Heads | PHILIPS | Philips Norelco HQ8 Dual Precision Replacement Heads (Pack of 2)

[TRENDING CONTEXT]
Product types selling heavily in the recent window before this purchase.
Top previous-week categories: Wigs (788), Hair Extensions (681), Nail Polish (556), Face Moisturizers (506), False Las
… (truncated)
```

- **target**: Replacement Heads | TERMATION | HQ8 Replacement Heads for Philips Norelco Shavers, OEM HQ8 Heads New Upgraded
- **base zero-shot query** (rank 5): Philips Norelco HQ8 Dual Precision Replacement Shaving Heads - 1 pack of 2, high-density, precision-engineered, stainless steel and plastic construction, designed for smooth, close, and comfortable shaving with minimal irritation, compatible with Philips Norelco HQ8 electric razors, ideal for daily use on sensitive skin
- **INTENT-Q query** (rank 1): Replacement Heads | PHILIPS | Philips Norelco HQ8 Dual Precision Replacement Heads

### personalized #3 — **failure case** (target rank 42630 → 43416)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Creams | Puriya | Puriya Hydrating, Soothing, Therapeutic Multi Purpose Daily Intensive 
- Nail Files & Buffers | Makartt | Makartt Nail File 100 180 Grit Emery Boards for Nails 10pcs Black Nail
- Shampoo & Conditioner Sets | Peaceful Squirrel | Vanicream, Free and Clear Shampoo, Conditioner and Body Wash Set, For 
- Curling Wands | SUPRENT | SUPRENT Curling Iron 1 inch with Ceramic Coating Barrel, 9 Adjustable 
- Straighteners | ROMANDO | Hair Straightener, Flat Iron, Professional Hair Straightener Flat Iron
- Toners & Astringents | Quinn's | Quinn’s Alcohol Free Witch Hazel with Aloe Vera 16 Ounce (Lavender)

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Curling Wands | SUPRENT | SUPRENT Curling Iron 1 inch with Ceramic Coating Barrel, 9 Adjustable 
- Straighteners | ROMANDO | Hair Straightener, Flat Iron, Professional Hair Straightener Flat Iron
- Toners & Astringents | Quinn's | Quinn’s Alcohol Free Witch Hazel w
… (truncated)
```

- **target**: Creams | Ancient Minerals | Ancient Minerals Magnesium Gel - 8oz Tube - Pure Genuine Zechstein Magnesium Chloride - Best for Massage, Topical Skin Dermal Absorption
- **base zero-shot query** (rank 42630): Ceramic coating curling wand with 9 temperature settings, 1-inch barrel, designed for smooth, heat-protected curls; specifically the SUPRENT Curling Iron 1 inch with Ceramic Coating Barrel, 9 Adjustable, known for even heat distribution and durability in repeated use, ideal for daily styling of fine to medium hair
- **INTENT-Q query** (rank 43416): Hair Straightener with Ceramic Coating, 9 Adjustable Temperature Settings, Lightweight Design, Suitable for Curly and Straight Hair Types, Brand: ROMANDO

## complementary

(361 of 512 sampled rows improve under INTENT-Q; 151 get worse.)

### complementary #1 — **win** (target rank 8972 → 1)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Clips | Hedume | Hedume 12 Pack Large Metal Hair Claw Clips, Hollow Non-slip Hair Catch
- Hairpieces | Winsky | WINSKY Blue Curly Clip in Colored Hair Extensions 100% Real Human Hair
- Hairpieces | AISI QUEENS | AISI QUEENS Clip in Bangs 100% Human Hair Extensions Brown Black Clip 
- Balms & Moisturizers | Burt's Bees | Burt's Bees Mothers Day Lip Balm Gifts for Mom, Tinted Moisturizing Li
- Deodorant | Crystal Essence | CRYSTAL™ Mineral Deodorant Spray- Body Deodorant With 24-Hour Odor Pro
- Hair Pins | FRCOLOR | FRCOLOR Stylish Hair Stick Vintage Hair Pin Women Hair Styling Hair Ma

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Balms & Moisturizers | Burt's Bees | Burt's Bees Mothers Day Lip Balm Gifts for Mom, Tinted Moisturizing Li
- Deodorant | Crystal Essence | CRYSTAL™ Mineral Deodorant Spray- Body Deodorant With 24-Hour Odor Pro
- Hair Pins | FRCOLOR | FRCOLOR Stylish Hair Stick Vintage Hair Pin Women Hair St
… (truncated)
```

- **target**: Hair Pins | TUPARKA | TUPARKA 18 PCS Hair Sticks Vintage Hair Pins Chinese Women Hair Chopsticks Pins Retro Vintage Decorative for Hair Diy Accessory（9 Design） (bronze)
- **base zero-shot query** (rank 8972): Hair serum for women, lightweight and heat-protective, formulated with argan oil and panthenol, designed to smooth frizz and add shine to styled hair, especially after using clip-in extensions or hairpins, brand: Burt's Bees or similar natural-focused line
- **INTENT-Q query** (rank 1): Hair Pins | FRCOLOR | FRCOLOR Stylish Hair Stick Vintage Hair Pin Women Hair Styling Hair Ma

### complementary #2 — **win** (target rank 12497 → 1)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Replacement Heads | PHILIPS | Philips Norelco Replacement Head for Series 7000 (SensoTouch 3D) and A
- Hair Brushes | Diane | Shampoo Scalp Massage Brush- 1 Brush, Assorted Colors
- Replacement Heads | Braun | Braun Series 9 90S Foil & Cutter Replacement Head, Compatible with Mod
- Replacement Heads | Braun | Braun 92S Series 9 Electric Shaver Replacement Foil and Cassette Cartr

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Hair Brushes | Diane | Shampoo Scalp Massage Brush- 1 Brush, Assorted Colors
- Replacement Heads | Braun | Braun Series 9 90S Foil & Cutter Replacement Head, Compatible with Mod
- Replacement Heads | Braun | Braun 92S Series 9 Electric Shaver Replacement Foil and Cassette Cartr

[TRENDING CONTEXT]
Product types selling heavily in the recent window before this purchase.
Top previous-week categories: Wigs (791), Hair Extensions (684), Nail Polish (595), Face Moisturizers (495), False Lashes (447),
… (truncated)
```

- **target**: Foil Shavers | Braun | Braun Series 9 Electric Shaver Replacement Head - 92S - Compatible with all Series 9 Electric Razors 9290cc, 9291cc, 9370cc, 9293s, 9385cc, 9390cc, 9330s, 9296cc, (Silver)
- **base zero-shot query** (rank 12497): Anti-hair loss serum with biotin and panthenol, 30ml bottle, for daily use to strengthen hair and reduce breakage, suitable for use after brushing and shaving, brand: OXO or Biotin Labs
- **INTENT-Q query** (rank 1): Replacement Heads | Braun | Braun Series 9 90S Foil and Cutter Replacement Head, Compatible with Model 90S and 92S for Seamless Shaving Performance

### complementary #3 — **failure case** (target rank 42638 → 43777)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Night Creams | Aveeno | Aveeno Ultra-Calming Nourishing Night Cream for Sensitive Skin with Ca
- Mascara | Neutrogena | Neutrogena Healthy Lengths Mascara for Stronger, Longer Lashes, Clump-
- Lotions | Aveeno | Aveeno Stress Relief Moisturizing Body Lotion with Lavender Scent, Nat
- Face Moisturizers | Simple | Simple Water Boost Hydrating Gel Cream, Face Moisturizer, 1.7 oz
- Oils | NOW | NOW Solutions, Organic Jojoba, Moisturizing Multi-Purpose Oil for Face
- False Lashes | Aillen | Aillen False Eyelashes Strip Lashes Natural Wispy Fluffy Lashes 6D Eff
- Eyelash Adhesives | KISS | iENVY by KISS Super Strong Hold Eyelash Adhesive Black (3 Pack) Brush 
- Eyeliner | Almay | Almay Liquid Eyeliner, Waterproof and Longwearing, Hypoallergenic, Cru
- Acrylic Powders & Liquids | Mia Secret | Mia Secret Professional Nail System Liquid Monomer 2 oz + Clear Acryli
- Hair Pins | AMMON | 200 Pcs Bobby Pins 2 Inch Hair Pins Kit Black Bobby Pins for Hair U Ha

[RECENT PURCHASES]
The sh
… (truncated)
```

- **target**: Styling Tools & Appliances | Hair Flair | Bonnet Hood Hair Dryer Attachment by Hair Flair • Suitable For All Types of Hair & Hair Extensions • Perfect For Travel • Award Winning Original Patent • Deluxe Softhood • Healthy & Damage Free (Black)
- **base zero-shot query** (rank 42638): Nail Polish | OPI | OPI Classic Nail Polish in 'Crimson Red', 10ml, Long-Lasting, Non-Toxic, Vegan, Smooth Application, High Coverage, Ideal for Daily Wear and Acrylic Nail Use with Liquid Monomer and Acrylic Powder System
- **INTENT-Q query** (rank 43777): Nail Polishes | OPI | OPI Nail System Gel Polish, 10ml, Vegan, Non-Toxic, Long-Lasting, Buildable, Smooth Finish for Natural-Looking Nail Enhancement

## trending

(294 of 512 sampled rows improve under INTENT-Q; 217 get worse.)

### trending #1 — **win** (target rank 71 → 1)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Creams & Lotions | Taliah Waajid | Taliah Waajid Shea Coco Curly Hair Soufflé for 3B-4B Hair (U036)
- Mascara | essence cosmetics | essence | Lash Princess False Lash Effect Mascara | Gluten & Cruelty F
- Wigs | Azkiu | Ginger Orange Lace Front Wigs Human Hair Colored Straight Lace Front W
- Hair Brushes | Brittny's | Brittny Professionals Wig Brush Combo
- Wigs | Sensationnel | Sensationnel Butta Lace Front Wig - Natural Pre-Plucked Hairline Hand-

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Wigs | Azkiu | Ginger Orange Lace Front Wigs Human Hair Colored Straight Lace Front W
- Hair Brushes | Brittny's | Brittny Professionals Wig Brush Combo
- Wigs | Sensationnel | Sensationnel Butta Lace Front Wig - Natural Pre-Plucked Hairline Hand-

[TRENDING CONTEXT]
Product types selling heavily in the recent window before this purchase.
Top previous-week categories: Wigs (959), Nail Polish (832), Hair Extensions (806), Face
… (truncated)
```

- **target**: Wigs | SENSAIRUITE | SENSAIRUITE HD Lace Front Wigs Human Hair 13x4 Body Wave Lace Front Wig 180% Density Transparent Frontal Wigs Human Hair Pre Plucked with Baby Hair Glueless Human Hair Wigs 22 Inches Natural Color
- **base zero-shot query** (rank 71): Wigs | Azkiu | Ginger Orange Lace Front Wigs - Human Hair, Colored, Straight, Lace Front, Pre-Plucked Hairline, Hand-Tied, 100% Human Hair, Slight Wave, Natural Look, Suitable for Daily Wear and Styling
- **INTENT-Q query** (rank 1): Wigs | Azkiu or Sensationnel | Human hair lace front wigs with natural pre-plucked hairline, colored or straight style, suitable for 3B-4B curl types, featuring a smooth, lightweight, and durable lace front material for daily wear and styling

### trending #2 — **win** (target rank 2 → 1)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Balms & Moisturizers | Blistex | Blistex RDC18219501-X12 Lip Medex, 0.25 Ounce (Pack of 12)
- Balms & Moisturizers | Blistex | Blistex Medicated Lip Balm with SPF 15 for Dryness, Chapping and Sooth
- Serums | Boots | Boots No7 Protect & Perfect Advanced Anti Aging Serum Bottle - 1 oz
- Lotions | Bath & Body Works | Bath Body Works Aromatherapy Sleep Lavender Chamomile 6.5 oz Body Loti
- Toners & Astringents | Neutrogena | Neutrogena Oil- and Alcohol-Free Facial Toner, Hypoallergenic Skin-Pur
- Serums | No.7 | No7 Protect & Perfect Intense ADVANCED Serum Bottle

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Lotions | Bath & Body Works | Bath Body Works Aromatherapy Sleep Lavender Chamomile 6.5 oz Body Loti
- Toners & Astringents | Neutrogena | Neutrogena Oil- and Alcohol-Free Facial Toner, Hypoallergenic Skin-Pur
- Serums | No.7 | No7 Protect & Perfect Intense ADVANCED Serum Bottle

[TRENDING CONTEXT]
Product types se
… (truncated)
```

- **target**: Serums | No7 | No7 Protect & Perfect Intense Advanced Serum - Hydrating Serum with Hyaluronic Acid - Serum For Wrinkles with Rice Protein & Alfalfa Complex - Anti Aging Face Serum with Matrix 3000+ Technology (1oz)
- **base zero-shot query** (rank 2): Serum | No7 Protect & Perfect Intense Advanced Serum Bottle - 1 oz, non-comedogenic, lightweight, hydrating formula with hyaluronic acid and vitamin C, designed for daily use to improve skin texture and brightness, suitable for all skin types, brand: No.7
- **INTENT-Q query** (rank 1): Serums | No7 | No7 Protect & Perfect Advanced Anti Aging Serum with Hyaluronic Acid and Vitamin C, lightweight, non-comedogenic, for daily anti-aging and hydration

### trending #3 — **failure case** (target rank 42143 → 43759)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Nail Art & Polish | ? | ZOYA Nail Polish
- Foundation | COVERGIRL | COVERGIRL+Olay Simply Ageless 3-in-1 Liquid Foundation Classic Ivory, 
- Balms & Moisturizers | Blistex | Blistex Lip Vibrance Lip Protectant 0.13 OZ (Pack of 3)
- Shampoos | Herbal Essences | Herbal Essences Herbal essences color me happy shampoo for colored hai

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Foundation | COVERGIRL | COVERGIRL+Olay Simply Ageless 3-in-1 Liquid Foundation Classic Ivory, 
- Balms & Moisturizers | Blistex | Blistex Lip Vibrance Lip Protectant 0.13 OZ (Pack of 3)
- Shampoos | Herbal Essences | Herbal Essences Herbal essences color me happy shampoo for colored hai

[TRENDING CONTEXT]
Product types selling heavily in the recent window before this purchase.
Top previous-week categories: Nail Polish (642), Wigs (544), Hair Extensions (507), Conditioners (434), Serums (427), Shampoos (383), Face Moisturizers (380), False Lash
… (truncated)
```

- **target**: Hair Brushes | Conair | Conair 2-in-1 Hot Air Curling Combo, Includes 1.5-inch Curl Brush and 1-inch Aluminum Bristle Brush
- **base zero-shot query** (rank 42143): Nail Polish in a dense, long-wear formula with a matte finish, featuring a soft pink to coral shade, brand ZOYA, known for its rich pigment and chip-resistant coating, ideal for everyday wear and nail art detailing.
- **INTENT-Q query** (rank 43759): Nail Polish with a matte or satin finish, featuring long-wear, chip-resistant formula and nourishing ingredients like silk amino acids or plant-based oils, brand ZOYA

## brand_loyalty

(294 of 512 sampled rows improve under INTENT-Q; 202 get worse.)

### brand_loyalty #1 — **win** (target rank 3 → 1)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Pomades | AMERICAN CREW | American Crew Classic Pomade 4 Pack 3 Ounces Each
- Hair Clippers | Fagaci | Fagaci Professional Hair Clippers with Extremely Fine Cutting, Cordles
- Pomades & Waxes | AMERICAN CREW | Men's Hair Pomade by American Crew (OLD VERSION), Medium Hold with Hig
- Finishing Trimmers | Audoc | Electric Pro Li Outline Trimmer T Blade Trimmer Grooming Kits Set Cord

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Hair Clippers | Fagaci | Fagaci Professional Hair Clippers with Extremely Fine Cutting, Cordles
- Pomades & Waxes | AMERICAN CREW | Men's Hair Pomade by American Crew (OLD VERSION), Medium Hold with Hig
- Finishing Trimmers | Audoc | Electric Pro Li Outline Trimmer T Blade Trimmer Grooming Kits Set Cord

[TRENDING CONTEXT]
Product types selling heavily in the recent window before this purchase.
Top previous-week categories: Wigs (894), Nail Polish (758), Hair Extensions (723), Face Moisturizers
… (truncated)
```

- **target**: Pomades & Waxes | AMERICAN CREW | Men's Hair Pomade by American Crew (OLD VERSION), Medium Hold with High Shine, 1.75 Oz (Pack of 1)
- **base zero-shot query** (rank 3): Men's hair pomade by American Crew, medium hold, dense, long-lasting, formulated with natural waxes and silicones, designed for styling and holding curly or thick hair, ideal for daily use in men's grooming, available in 3-ounce containers, part of the American Crew Classic line
- **INTENT-Q query** (rank 1): Pomades | AMERICAN CREW | Men's Hair Pomade with Medium Hold, dense, long-lasting formula for styling and setting men's hair, formulated with natural waxes and polymers for smooth application and hold

### brand_loyalty #2 — **win** (target rank 18507 → 1)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- Shampoo & Conditioner Sets | WOW Skin Science | WOW Skin Science Apple Cider Vinegar Shampoo & Conditioner Set with Co
- Serums | Eclat Skincare | Vitamin C Face Serum - Hyaluronic Acid, Retinol, & Vit E - Anti Aging 
- Hot-Air Brushes | REVLON | Revlon 1200W Perfect Style Hot Air Kit | Style, Curl, and Volumize, 3 
- Conditioners | MAJESTIC PURE | MAJESTIC PURE Biotin Conditioner for Hair Loss - Thickening & Volumizi

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Serums | Eclat Skincare | Vitamin C Face Serum - Hyaluronic Acid, Retinol, & Vit E - Anti Aging 
- Hot-Air Brushes | REVLON | Revlon 1200W Perfect Style Hot Air Kit | Style, Curl, and Volumize, 3 
- Conditioners | MAJESTIC PURE | MAJESTIC PURE Biotin Conditioner for Hair Loss - Thickening & Volumizi

[TRENDING CONTEXT]
Product types selling heavily in the recent window before this purchase.
Top previous-week categories: Nail Polish (907), Hair Extensions (7
… (truncated)
```

- **target**: Shampoos | MAJESTIC PURE | Majestic Pure Biotin Shampoo for Hair Growth - Volumizing Shampoo for Hair Loss - with DHT-3 Blocker - Hydrating & Nourishing - Sulfate Free, for Men & Women - Thin Hair Shampoo - 16 fl oz
- **base zero-shot query** (rank 18507): Eclat Skincare Vitamin C Face Serum with Hyaluronic Acid, Retinol, and Vitamin E for anti-aging, hydration, and brightening; formulated with clinically proven active ingredients to reduce fine lines, improve skin texture, and protect against environmental damage; suitable for daily use on all skin types; designed for mature and normal skin seeking visible results over time.
- **INTENT-Q query** (rank 1): Conditioner | Biotin-Infused | Thickening & Volumizing | Hair Loss Prevention | MAJESTIC PURE

### brand_loyalty #3 — **failure case** (target rank 43567 → 43669)

```
[PURCHASE HISTORY]
Oldest to newest. The target purchase is not included. Each line: category | brand | title.
- False Lashes | Ardell | Ardell Deluxe Pack Lash, 110 (pack of 2)
- Eyelash Adhesives | ESQIDO | Companion Eyelash Glue - Dries Clear, Latex-Free | Best Hypoallergenic
- False Lashes | Ardell | Ardell False Eyelashes Demi Wispies Brown (4 Pack)
- False Lashes | Ardell | (3 Pack) ARDELL False Eyelashes - BABY DEMI Wispies Black
- Eyelash Adhesives | NOON'S UP | [NOON’S UP Lash Glue] Waterproof 24 Hours Long-Lasting Eyelash Glue: E
- Stickers & Decals | Kalolary | Kalolary 29Pcs Nail Stickers Water Transfer Fresh Nail Decals for Nail
- False Eyelashes & Adhesives | EMEDA | 10 pairs False Eyelashes Natural Look Eyelashes Soft Fake Lashes 100% 
- Shaving Gels | Tree Hut | Tree Hut bare Moisturizing Shave Oil, Tahitian Bean, Vanilla, 7.7 Fl O

[RECENT PURCHASES]
The shopper's most recent purchases (the immediate lead-in to the next purchase).
- Stickers & Decals | Kalolary | Kalolary 29Pcs Nail Stickers Water Transfer Fresh Nail Decals for Nail
- False Eyelashes & Adhesives | EM
… (truncated)
```

- **target**: Scrubs | Tree Hut | Tree Hut Bare Shave Prep Sugar Scrub, 9oz, Essentials for Soft, Smooth, Bare Skin
- **base zero-shot query** (rank 43567): False Lashes | Ardell | Ardell Deluxe Pack Lash, 110 (pack of 2) - 110 individual false lashes in a deluxe pack, designed for natural, voluminous volume with a soft, wispy texture, ideal for everyday wear or special occasions, made with high-quality synthetic fibers, applies smoothly with minimal clumping, and pairs with Ardell's hypoallergenic adhesive for a secure, long-lasting hold.
- **INTENT-Q query** (rank 43669): False Lashes | Ardell | Deluxe Pack or Demi Wispies style false eyelashes with natural lash look, hypoallergenic adhesive, latex-free, suitable for daily wear and lash extension use

