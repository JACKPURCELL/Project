# F2 — generated query case studies: mind

Base = `Qwen/Qwen3-4B-Instruct-2507` zero-shot on the same prompt. Ranks are the target's position in the impression pool, lower is better. Contexts are truncated for reading.

## Surface form: what training changed about how the queries are written

| arm | queries using the catalogue's `|` field separator | mean words | parse rate |
|---|---|---|---|
| base per-intent (zero-shot) | 0.1% | 65.3 | 0.998 |
| INTENT-Q | 0.0% | 57.2 | 1.000 |

## personalized

(165 of 512 sampled rows improve under INTENT-Q; 172 get worse.)

### personalized #1 — **win** (target rank 71 → 1)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [news/newsus] Officer in viral-video shoplifting incident to be fired: Police chief - The police chief of Phoenix said the Disciplinary Review Board's recommendation of a six-week unpaid suspension was not "sufficient" for | entities: Discipline
- [travel/travelnews] The 'Joker' stairs might be New York's latest tourist attraction - Fans of the "Joker" movie, which hit theaters earlier this month, are making the stairs featured in the film New York's newest tourist
- [news/newspolitics] Tim Ryan drops out of presidential race - Rep. Tim Ryan announced his decision to end his campaign, stating he would run again for his House seat. | entities: Tim Ryan (Ohio politician), United States House of Representatives
- [news/newspolitics] 'Justice Kennedy' Trends as Pete Buttigieg Criticized for Wanting More Judges Like Him: 'More Like INjustice Kennedy' - "The idea here is you get more justices who think for themselves. Justices like Justice Kennedy," Buttigieg said in a recent sit-down | entities: Pete Buttigieg,
… (truncated)
```

- **target**: [news/newsus] Leaked Stephen Miller Emails to Breitbart Directed Race, Anti-Immigrant News Coverage
- **base zero-shot query** (rank 71): Dwayne Johnson's gnarly palm, displayed in a recent Instagram snap, is highlighted as a testament to a life lived without lifting gloves, emphasizing his physical endurance and active lifestyle in the context of fitness and personal achievement.
- **INTENT-Q query** (rank 1): A white supremacist group hiding in plain sight in El Paso, Texas, is under investigation following the August 3 mass shooting that killed 22 people, most of them Latinos, with the story highlighting the group's ties to racism and gun violence, aligning with the user's recent session focus on extremist groups and racial tensions in the United States.

### personalized #2 — **win** (target rank 4 → 1)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [sports/baseball_mlb] MLB world reacts to Aníbal Sánchez losing no-hitter in eighth inning of NLCS Game 1 - Washington Nationals' pitcher Anibal Sanchez stole the show of Game 1 of the NLCS and nearly became a part of MLB history before his no-hit | entities: Aníbal Sánchez, Major League Baseball, Washington Nationals
- [finance/finance-companies] Harley-Davidson halts production of new electric motorcycles - Harley-Davidson has halted production and deliveries of its new LiveWire electric motorcycle after reportedly discovering a problem with | entities: Harley-Davidson, Harley-Davidson LiveWire, Electric motorcycles and scooters
- [sports/baseball_mlb] Off to the World Series, these Nationals have proved everyone wrong - This unexpected joyride of a season could hold more promise yet. | entities: Washington Nationals, World Series
- [sports/more_sports] High school soccer: Chloe DeLyser sets record for most goals scored - Chloe DeLyser, an Ohio State commit, scored her 317th goal Tuesday night, setting a
… (truncated)
```

- **target**: [news/newsus] College gymnast dies following training accident in Connecticut, [news/newscrime] Utah death-row inmate featured in best-selling book dies
- **base zero-shot query** (rank 4): The Los Angeles Rams are facing criticism for their $134 million investment in quarterback Jared Goff, with analysts arguing that the financial commitment is coming at a high cost to the team's performance and stability, as Goff has struggled to deliver consistent results despite the massive contract extension signed this offseason.
- **INTENT-Q query** (rank 1): A Utah death-row inmate who killed his brother's wife and her toddler in a 2018 incident is reported to have died, following news of his connection to a best-selling true crime book and his status as a high-profile inmate in Salt Lake City, aligning with the user's recent engagement with criminal justice and fugitive-related stories in the current session.

### personalized #3 — **failure case** (target rank 147 → 180)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [sports/football_nfl] Report: Chiefs QB Mahomes expected to miss 4-6 weeks - Chiefs quarterback Patrick Mahomes escaped significant ligament damage when he dislocated his right kneecap. | entities: Patrick Mahomes, Kansas City Chiefs
- [tv/tvnews] Rosie O'Donnell: Barbara Walters Isn't 'Up to Speaking to People' Right Now - Rosie O'Donnell: Barbara Walters Isn't 'Up to Speaking to People' Right Now | entities: Rosie O'Donnell
- [lifestyle/lifestyledidyouknow] 37 Things Americans Do That Confuse the Rest of the World - What's up with those bathroom stalls?
- [entertainment/celebrity] Debunking the week's tabloid stories: Oct. 18, 2019 - A round-up of the week's tabloid stories that totally missed the mark.
- [sports/football_nfl] Six teams on upset alert in NFL Week 7 - Week 7 offers plenty of intriguing matchups, and these six teams are on upset watch. | entities: National Football League
- [weather/weathertopstories] New tropical depression to unleash flooding rainfall across southwest Mexico early this w
… (truncated)
```

- **target**: [sports/football_nfl] Robert Kraft reportedly told Rob Gronkowski he wants him to come back before season's end
- **base zero-shot query** (rank 147): A comic strip titled 'Pluggers' by Gary Brookins is being shared in a humor section, featuring a recurring satirical take on everyday office and social interactions through a group of exaggerated, relatable characters. The story continues the established tone and format of the 'Pluggers' series, which uses absurd yet familiar scenarios to highlight workplace dynamics, small talk, and interpersonal awkwardness. The content centers on the characters' interactions, their dialogue, and the comedic timing that defines the strip, aligning with the user's recent engagement with humor-based comics and their long-term interest in specific, niche entertainment formats.
- **INTENT-Q query** (rank 180): A news story about the rare Mercury transit visible in the sky, highlighting its astronomical significance and visibility across Asia and Earth, aligning with the user's recent interest in humor and quirky entertainment through comics, specifically 'Pluggers' by Gary Brookins, and their current session focus on space and observational events.

## exploratory

(242 of 512 sampled rows improve under INTENT-Q; 137 get worse.)

### exploratory #1 — **win** (target rank 3 → 1)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [tv/tvnews] 'Wheel Of Fortune' Guest Delivers Hilarious, Off The Rails Introduction - We'd like to solve the puzzle, Pat: Blair Davis' loveless marriage? On Monday, "Wheel of Fortune" welcomed as a new contestant trucking | entities: Pat Sajak, Wheel of Fortune (American game show), Cardiff-by-the-Sea, Encinitas, California
- [news/newscrime] 'I killed the old lady, and I am sorry': Girl, 15, held without bail in stabbing death of Mass. woman - FALL RIVER, Mass. -- A 15-year-old girl was ordered held without bail after her arraignment Monday on a charge of murder for allegedly | entities: Massachusetts, Fall River, Massachusetts, Rochester, New York
- [news/newsus] Soldier wounded searching for Bergdahl dies - Allen's unit was ambushed when they were looking for Bergdahl after he deserted his base in 2009 | entities: Bowe Bergdahl
- [tv/tv-celebrity] Woman, suspect dead at 'Tarzan' actor Ron Ely's California residence - Ron Ely, who portrayed Tarzan in the TV series in the 60s, was not harmed and is alive
… (truncated)
```

- **target**: [travel/travelnews] FAA threatened to ground 38 Southwest Airlines jets over maintenance concerns, report says
- **base zero-shot query** (rank 3): A year after the deadliest wildfire in California history destroyed Paradise, residents and officials are honoring the victims and reflecting on the community's resilience, as the area pauses to remember the lives lost and the impact of the fire that devastated homes and lives in the region.
- **INTENT-Q query** (rank 1): A recent ambush in Mexico has left nine Mormon children injured or killed, with survivors recounting efforts to save each other in the darkness, tying into the user's recent clicks on Lufthansa flight cancellations and the Paradise wildfire memorial, highlighting a new focus on international incidents involving religious communities in Mexico, specifically in the context of a violent attack where children were targeted, aligning with the current session's shift toward global safety and community trauma in remote or vulnerable settings.

### exploratory #2 — **win** (target rank 3 → 1)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [autos/autostrucks] What It's Like Driving a Honda Ridgeline Baja Race Truck - 80 mph in the dirt and sand is as exhilarating as it is comfortable | entities: Truck racing
- [health/health-news] Man opens up about losing limbs after rare case of strep throat - The ordeal began with a sore throat and stomach pain. | entities: Streptococcal pharyngitis
- [video/viral] Cummings' widow responds to Trump's attacks, gets standing ovation - Dr. Maya Rockeymoore Cummings, the widow of the late Rep. Elijah Cummings, appeared to respond to President Trump's previous attacks of her | entities: Maya Rockeymoore Cummings, Donald Trump, Democratic-Republican Party
- [movies/movienews] 'Joker' Congratulated With Expletive By Ryan Reynolds For Setting R-Rated Box Office Record - In Cole Porter's 1934 song Anything Goes, the composer noted, "In olden days, a glimpse of stocking/Was looked on as something shocking/But | entities: Ryan Reynolds, Motion Picture Association of America film rating system, Cole Porter
- [news/ne
… (truncated)
```

- **target**: [music/musicnews] Drake Has Something to Say to the ''Kids'' Who Booed Him Off Stage
- **base zero-shot query** (rank 3): A fugitive wanted by the FBI for a serious crime has publicly offered to surrender, claiming his attempts to contact authorities have been ignored by the U.S. government, marking a rare moment of direct engagement between a high-priority fugitive and federal law enforcement amid ongoing national attention on justice and accountability.
- **INTENT-Q query** (rank 1): Lil Pump is bitten by a snake during the filming of his music video, resulting in visible injuries captured on video, marking a recent incident in his public appearances that aligns with the user's current interest in high-energy, unexpected celebrity moments involving physical harm or accidents.

### exploratory #3 — **failure case** (target rank 130 → 139)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [video/lifestyle] WATCH: Prince Harry gets emotional as he talks about parenthood - Speaking at the WellChild Awards in London on Tuesday night, honoring seriously ill children and young people, Prince Harry paused and took | entities: Prince Harry, Duke of Sussex, Meghan, Duchess of Sussex, London, Ontario
- [video/science] Archaeologists open ancient coffins in Egypt - After 30 ancient coffins were unearthed "completely by accident" in Egypt this week, archaeologists are now taking a closer look. Two of | entities: Weekend Today, NBC
- [tv/tv-gallery] 14 celebrities who got rejected by 'Saturday Night Live' and went on to become famous in their own right - Even though these stars auditioned for the popular NBC series and were turned down, they've had huge careers in the comedy world. | entities: Saturday Night Live, NBC

[CURRENT SESSION]
The most recent clicks before this impression. The current clicked news is never shown as clicked.
- [entertainment/entertainment-celebrity] Celebrity plastic surgery t
… (truncated)
```

- **target**: [lifestyle/lifestylehomeandgarden] What It Was Like Inside the Homes of the Pilgrims
- **base zero-shot query** (rank 130): Jennifer Aniston pays tribute to 'Friends' in iconic PCAs speech at the 2019 People's Choice Awards, highlighting the show's cultural impact and her personal connection to the series during a heartfelt moment that resonates with fans across the country.
- **INTENT-Q query** (rank 139): Jennifer Aniston's rare look at her natural hair texture during the People's Choice Awards highlights her recent focus on authentic, unaltered beauty, aligning with the user's current session of interest in celebrity personal appearances and aesthetic transformations, particularly in the context of high-profile award events and media moments involving stars like Cardi B and Sharon Osbourne.

## trending

(146 of 512 sampled rows improve under INTENT-Q; 127 get worse.)

### trending #1 — **win** (target rank 2 → 1)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
none

[CURRENT SESSION]
The most recent clicks before this impression. The current clicked news is never shown as clicked.
- [lifestyle/lifestylebuzz] Photographer Crosses Paths With A Black Cat Unlike Any He's Seen Before - Some people might think crossing paths with a black cat is a bad omen but for wildlife photographer George Turner, his encounter with one

[TRENDING CONTEXT]
Popular topics available before this impression.
Top trending categories: news (9), lifestyle (2), sports (2), music (1), autos (1), foodanddrink (1). Trending stories: "Broadway Actress Laurel Griggs Dies at Age 13" [music, 142 clicks]; "Roommate, her boyfriend charged in death of missing Atlanta student" [news, 99 clicks]; "'Baby Trump' balloon slashed at Alabama appearance" [news, 84 clicks]; "Missing California hiker found dead at top of glacier just weeks before baby was due" [news, 69 clicks]; "Last known Pearl Harbor survivor in Mass. dies at 98" [news, 56 clicks]; "Rep. Ilhan Omar is accused of 'dog whistle' anti-Semitism af
… (truncated)
```

- **target**: [music/musicnews] Broadway Actress Laurel Griggs Dies at Age 13
- **base zero-shot query** (rank 2): Photographer George Turner encountered a black cat unlike any he's seen before during a wildlife photography trip, an event that sparked widespread attention on lifestyle and animal encounter platforms, aligning with his recent interest in unusual animal encounters and personal adventures in nature.
- **INTENT-Q query** (rank 1): A Broadway actress named Laurel Griggs, who was 13 years old, has died, sparking attention in the music and entertainment community, with reports linking her passing to the Broadway theatre and Saturday Night Live season 13, aligning with current trends in lifestyle and music, and following the user's recent interest in a wildlife photography story involving a black cat.

### trending #2 — **win** (target rank 13 → 1)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [finance/finance-companies] Costco is going to extremes to keep its rotisserie chickens at $4.99 - At the back of Costco's stores, past the televisions, jewelry, jumbo-sized ketchup jugs and tubs of mixed nuts, is one of the retailer's | entities: Costco
- [entertainment/entertainment-celebrity] Bella Hadid and The Weeknd are officially back together, plus more news - Bella Hadid and The Weeknd are officially back together, plus more celebrity news for Oct. 11, 2019. | entities: Bella Hadid, The Weeknd
- [news/newsus] Shepard Smith leaving Fox News - Longtime Fox News host Shepard Smith is leaving the network after 23 years, saying he plans to "begin a new chapter." | entities: Shepard Smith, Fox News
- [movies/movienews] Robert Forster, Oscar-Nommed Star of 'Jackie Brown,' Dies at 78 - Robert Forster, a prolific character actor who was nominated for an Oscar for Quentin Tarantino's "Jackie Brown" and appeared in more than | entities: Robert Forster, Jackie Brown, Quentin Tarantino
- [news/newsus] Texas po
… (truncated)
```

- **target**: [news/newsus] 'It's not over': Sarah Palin says she is fighting to repair her marriage
- **base zero-shot query** (rank 13): Gwen Stefani reveals new nickname for her and Blake Shelton, sparking fan excitement as the singer shares the playful moniker during a recent interview, highlighting their growing public bond and the fun dynamic between the country music star and pop icon, with details from the entertainment celebrity news segment that aligns with trending celebrity culture and recent buzz around music partnerships.
- **INTENT-Q query** (rank 1): Sarah Palin is actively working to repair her marriage, stating 'it's not over' in a recent interview, making her a top trending news story amid broader discussions on personal and political life, aligning with the reader's prior interest in celebrity relationships and current engagement with high-profile figures like Meghan Markle and Prince Harry.

### trending #3 — **failure case** (target rank 84 → 94)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [sports/more_sports] Eddy Merckx Hospitalized for Serious Head Injury Following Bike Crash - The five-time Tour de France winner was injured Sunday during a bike outing with friends. | entities: Eddy Merckx, Tour de France
- [autos/autosnews] Barely Legal: First 2017 Ford GT Off Sales Embargo Sells For $1.54 Million | entities: Ford GT
- [news/newsus] Top education department official resigns, proposes plan to wipe out student debt - A. Wayne Johnson, who served under Secretary Betsy DeVos, announced his proposal as part of a bid for a U.S. Senate seat appointment in | entities: United States Department of Education, Betsy DeVos, United States Senate
- [finance/markets] California's legal weed profits going up in smoke - Nearly three years after California legalized marijuana, the profit outlook for this budding business looks cloudy. | entities: California
- [news/newspolitics] Mitch McConnell snubbed by Elijah Cummings' pallbearer in handshake line at U.S. Capitol ceremony - A pallbearer appeared to refu
… (truncated)
```

- **target**: [news/newsworld] Navy Submarine, Missing for 75 Years, Is Found Off Okinawa
- **base zero-shot query** (rank 84): Charles Rogers, the former Michigan State football and Detroit Lions star, died at the age of 38 following a sudden passing, sparking widespread mourning in the sports community and reigniting memories of his legendary career in the NFL and college football.
- **INTENT-Q query** (rank 94): Charles Rogers, the former Michigan State football and Detroit Lions star, has died at 38, a story that aligns with the user's recent interest in sports and current session clicks on NFL-related content, including Donald Trump Jr.'s reflection on a 'View' chat involving sports figures, making this a highly relevant and trending sports event in the current context.

## zeitgeist

(203 of 512 sampled rows improve under INTENT-Q; 128 get worse.)

### zeitgeist #1 — **win** (target rank 2 → 1)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [sports/football_nfl] Patriots reportedly trying to acquire a star wide receiver - The Patriots reportedly would prefer a receiver who could "instantly command a defense's respect, alleviate Edelman's burden and help | entities: New England Patriots, Tom Brady, Julian Edelman
- [travel/travelarticle] One hospitalized after car goes over bridge and into river in North Olmsted | entities: North Olmsted, Ohio
- [health/health-news] 'The face of heroin': Mom shares haunting before and after pics of addiction - Jennifer Salfen-Tracy distributed images of her son in the hopes of finding him and raising awareness about addiction.
- [weather/weathertopstories] Power restored for more than 4,000 people in Cuyahoga County - More than 4,300 people were without power across Cuyahoga County Saturday afternoon, FirstEnergy reported. It is unknown at this time what | entities: Cuyahoga County, Ohio, Broadview Heights, Ohio, Brecksville, Ohio
- [autos/autostrucks] The Chevy Silverado 1500 Is Now a Desert Race Truck - The
… (truncated)
```

- **target**: [sports/football_nfl] Charles Rogers, former Michigan State football, Detroit Lions star, dead at 38
- **base zero-shot query** (rank 2): A Porsche vehicle crashed into a red brick building in Toms River, New Jersey, after going airborne off a median, killing two people and sparking a surge of news coverage in the region amid a broader burst of stories about Ohio, Cleveland, and Michigan. The incident occurred near O'Hare International Airport's regional network and coincides with a spike in traffic-related and transportation safety reports, particularly in areas with high vehicle activity and recent weather disruptions. The event is part of a larger wave of breaking news tied to New Jersey, with local authorities and media focusing on the crash's cause, safety regulations, and the impact on regional infrastructure.
- **INTENT-Q query** (rank 1): Charles Rogers, the former Michigan State football star and Detroit Lions' second overall pick, has died at 38, sparking a surge of news in Michigan and Ohio amid broader coverage of veterans and military connections, aligning with the current burst in Ohio and Michigan and the user's prior interest in NFL football and regional sports stories.

### zeitgeist #2 — **win** (target rank 25 → 1)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [tv/tvnews] 'Wheel Of Fortune' Guest Delivers Hilarious, Off The Rails Introduction - We'd like to solve the puzzle, Pat: Blair Davis' loveless marriage? On Monday, "Wheel of Fortune" welcomed as a new contestant trucking | entities: Pat Sajak, Wheel of Fortune (American game show), Cardiff-by-the-Sea, Encinitas, California
- [sports/football_nfl] NFL world reacts to officials handing Packers win over Lions - It's a regular occurrence for NFL officiating to cause controversy, with the Packers seeming to benefit from a questionable call against | entities: Green Bay Packers, Detroit Lions, National Football League
- [sports/football_nfl] XFL Draft live: Cardale Jones, among notable QBs assigned to teams - Cardale Jones and Landry Jones were two of eight quarterbacks assigned to XFL squads. Cardale Jones will join DC, and Landry will play for | entities: Cardale Jones, XFL Draft, Quarterback
- [sports/football_nfl] NFL bust Ryan Leaf explained why he's worried about Baker Mayfield - Time to worry about Baker
… (truncated)
```

- **target**: [sports/football_nfl] Charles Rogers, former Michigan State football, Detroit Lions star, dead at 38
- **base zero-shot query** (rank 25): Veterans Day is driving a surge in news coverage, with 60 new stories emerging in the last six hours, including a list of 60+ restaurants across the U.S. where veterans can eat free with their military ID. This aligns with the burst signal in Ohio, Chicago, and Michigan, where local events and community responses to Veterans Day are intensifying. The story highlights real-world access points for veterans, featuring locations such as New Jersey, where a local town is hosting a free meal event, and connects to broader national themes of recognition and support. Given the reader's long-term interest in sports, military, and community events—evident in clicks on NFL, veterans' issues, and local news—the story about free meals for veterans during Veterans Day stands out as the most relevant and timely burst event.
- **INTENT-Q query** (rank 1): Charles Rogers, the former Michigan State football star and Detroit Lions standout, has died at 38, sparking a surge of attention in Michigan and Chicago amid ongoing NFL discussions about legacy and player health, aligning with the reader's history of interest in sports figures and regional narratives, particularly in the Midwest.

### zeitgeist #3 — **failure case** (target rank 142 → 146)

```
[LONG-TERM CLICK HISTORY]
Older clicked news, excluding the current session.
- [tv/tv-celebrity] Miguel Cervantes' Wife Reveals Daughter, 3, 'Died in My Arms' After Entering Hospice Care - Miguel Cervantes' Wife Reveals Daughter 'Died in My Arms' After Hospice Care | entities: Hospice, Coat of arms
- [entertainment/celebrity] See what your favorite stars look like without makeup - They get glammed up for red carpet events, but in their downtime, celebrities from Katie Holmes to Emma Stone prefer to let their natural | entities: Kim Kardashian, Katie Holmes, Kate Hudson
- [foodanddrink/foodnews] Panera Bread worker fired after TikTok exposed frozen mac and cheese - On Friday, the poster said on Twitter that she was fired for the video, showing her place a frozen bag of macaroni and cheese into a vat of | entities: Panera Bread, TikTok, Twitter
- [entertainment/celebrity] The 35 Best (and Most Hilarious) Halloween Costumes Ever Worn by Celebrities - In case you need some inspiration.
- [news/newsus] NBC News President Hits Back at Ronan Farrow's Book: "We Have No Secrets and Nothing to
… (truncated)
```

- **target**: [health/health-news] LASIK eye surgery should be taken off market, ex-FDA adviser says
- **base zero-shot query** (rank 142): Prince Harry and Meghan Markle just shared a never-before-seen photo of baby Archie with his 'Grandpa' Prince Charles to celebrate his birthday, marking a rare and emotional royal moment amid ongoing public interest in the Sussex family's private life and their relationship with the monarchy.
- **INTENT-Q query** (rank 146): Prince Harry and Meghan Markle have shared a never-before-seen photo of baby Archie with his grandfather Prince Charles to celebrate his birthday, a story that surged in the last six hours amid broader royal interest and aligns with the reader's history of engaging with royal family updates and celebrity personal moments.

