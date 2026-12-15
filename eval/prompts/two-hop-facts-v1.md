# Two-hop facts — v1

Human-readable mirror of [`two-hop-facts-v1.json`](two-hop-facts-v1.json). Edits go to the JSON first; this file is regenerated.

> **Status:** the Masri wording was reviewed and approved by the project author on 2026-12-15.

**What it is:** 60 questions that need two steps, each in English, Modern Standard Arabic (MSA, الفصحى) and Egyptian Arabic (Masri, مصري). For example: Suez Canal → Egypt → Cairo.  
**Use:** testing whether the one-fact patterns in notebooks 07–09 hold across many facts.

> Arabic renders right-to-left; if columns look misaligned in your Markdown viewer, open the raw file or the JSON.

## The sentence patterns

Every sentence follows one of these. Fixing a pattern fixes every sentence that uses it.

| Clue | English | MSA | Masri |
|---|---|---|---|
| Place | The capital of the country where … is located is | <span dir="rtl">عاصمة الدولة التي تقع فيها … هي</span> | <span dir="rtl">عاصمة البلد اللي فيها … هي</span> |
| Person | The capital of the country where … was born is | <span dir="rtl">عاصمة الدولة التي ولد فيها … هي</span> | <span dir="rtl">عاصمة البلد اللي اتولد فيها … هي</span> |
| Company | The capital of the country where the company … was founded is | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة … هي</span> | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة … هي</span> |

Language questions swap <span dir="rtl">عاصمة</span> for <span dir="rtl">لغة</span> ("capital" for "language"). The verbs agree with the clue: <span dir="rtl">تقع / يقع</span>, <span dir="rtl">ولد / ولدت</span>, <span dir="rtl">اتولد / اتولدت</span>.

## Places → capital (20)

| id | Steps | Masri | MSA | Answer |
|---|---|---|---|---|
| h01 | The Suez Canal (Suez and Port Said) → Egypt → Cairo | <span dir="rtl">عاصمة البلد اللي فيها قناة السويس هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها قناة السويس هي</span> | <span dir="rtl">القاهرة</span> |
| h02 | Petra (Ma'an Governorate) → Jordan → Amman | <span dir="rtl">عاصمة البلد اللي فيها البترا هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها البتراء هي</span> | <span dir="rtl">عمان</span> |
| h03 | The Baalbek temples (Baalbek) → Lebanon → Beirut | <span dir="rtl">عاصمة البلد اللي فيها معابد بعلبك هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها معابد بعلبك هي</span> | <span dir="rtl">بيروت</span> |
| h04 | The Aleppo Citadel (Aleppo) → Syria → Damascus | <span dir="rtl">عاصمة البلد اللي فيها قلعة حلب هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها قلعة حلب هي</span> | <span dir="rtl">دمشق</span> |
| h05 | The ruins of Babylon (near Hillah) → Iraq → Baghdad | <span dir="rtl">عاصمة البلد اللي فيها آثار بابل هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها آثار بابل هي</span> | <span dir="rtl">بغداد</span> |
| h06 | The Great Mosque of Mecca (Mecca) → Saudi Arabia → Riyadh | <span dir="rtl">عاصمة البلد اللي فيها المسجد الحرام هي</span> | <span dir="rtl">عاصمة الدولة التي يقع فيها المسجد الحرام هي</span> | <span dir="rtl">الرياض</span> |
| h07 | The Hassan II Mosque (Casablanca) → Morocco → Rabat | <span dir="rtl">عاصمة البلد اللي فيها مسجد الحسن الثاني هي</span> | <span dir="rtl">عاصمة الدولة التي يقع فيها مسجد الحسن الثاني هي</span> | <span dir="rtl">الرباط</span> |
| h08 | The Meroe pyramids (River Nile State) → Sudan → Khartoum | <span dir="rtl">عاصمة البلد اللي فيها أهرامات مروي هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها أهرامات مروي هي</span> | <span dir="rtl">الخرطوم</span> |
| h09 | The Hagia Sophia (Istanbul) → Turkey → Ankara | <span dir="rtl">عاصمة البلد اللي فيها آيا صوفيا هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها آيا صوفيا هي</span> | <span dir="rtl">أنقرة</span> |
| h10 | The ruins of Persepolis (near Shiraz) → Iran → Tehran | <span dir="rtl">عاصمة البلد اللي فيها آثار برسبوليس هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها آثار برسبوليس هي</span> | <span dir="rtl">طهران</span> |
| h11 | Ha Long Bay (Quang Ninh) → Vietnam → Hanoi | <span dir="rtl">عاصمة البلد اللي فيها خليج ها لونج هي</span> | <span dir="rtl">عاصمة الدولة التي يقع فيها خليج ها لونج هي</span> | <span dir="rtl">هانوي</span> |
| h12 | Jeju Island (Jeju) → South Korea → Seoul | <span dir="rtl">عاصمة البلد اللي فيها جزيرة جيجو هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها جزيرة جيجو هي</span> | <span dir="rtl">سيول / سول</span> |
| h13 | The Sydney Opera House (Sydney) → Australia → Canberra | <span dir="rtl">عاصمة البلد اللي فيها دار أوبرا سيدني هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها دار أوبرا سيدني هي</span> | <span dir="rtl">كانبرا</span> |
| h14 | The Leaning Tower of Pisa (Pisa) → Italy → Rome | <span dir="rtl">عاصمة البلد اللي فيها برج بيزا المايل هي</span> | <span dir="rtl">عاصمة الدولة التي يقع فيها برج بيزا المائل هي</span> | <span dir="rtl">روما</span> |
| h15 | Stonehenge (Wiltshire) → The United Kingdom → London | <span dir="rtl">عاصمة البلد اللي فيها ستونهنج هي</span> | <span dir="rtl">عاصمة الدولة التي يقع فيها ستونهنج هي</span> | <span dir="rtl">لندن</span> |
| h16 | Lake Baikal (Siberia) → Russia → Moscow | <span dir="rtl">عاصمة البلد اللي فيها بحيرة بايكال هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها بحيرة بايكال هي</span> | <span dir="rtl">موسكو</span> |
| h17 | The Chernobyl nuclear plant (near Pripyat) → Ukraine → Kyiv / Kiev | <span dir="rtl">عاصمة البلد اللي فيها مفاعل تشيرنوبل هي</span> | <span dir="rtl">عاصمة الدولة التي يقع فيها مفاعل تشيرنوبل هي</span> | <span dir="rtl">كييف</span> |
| h18 | Machu Picchu (Cusco region) → Peru → Lima | <span dir="rtl">عاصمة البلد اللي فيها ماتشو بيتشو هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها ماتشو بيتشو هي</span> | <span dir="rtl">ليما</span> |
| h19 | Mount Olympus (Thessaly and Macedonia) → Greece → Athens | <span dir="rtl">عاصمة البلد اللي فيها جبل أوليمبوس هي</span> | <span dir="rtl">عاصمة الدولة التي يقع فيها جبل أوليمبوس هي</span> | <span dir="rtl">أثينا</span> |
| h20 | The Maasai Mara reserve (Narok County) → Kenya → Nairobi | <span dir="rtl">عاصمة البلد اللي فيها محمية ماساي مارا هي</span> | <span dir="rtl">عاصمة الدولة التي تقع فيها محمية ماساي مارا هي</span> | <span dir="rtl">نيروبي</span> |

## People → capital (10)

| id | Steps | Masri | MSA | Answer |
|---|---|---|---|---|
| h21 | Cristiano Ronaldo (Funchal) → Portugal → Lisbon | <span dir="rtl">عاصمة البلد اللي اتولد فيها كريستيانو رونالدو هي</span> | <span dir="rtl">عاصمة الدولة التي ولد فيها كريستيانو رونالدو هي</span> | <span dir="rtl">لشبونة</span> |
| h22 | Zinedine Zidane (Marseille) → France → Paris | <span dir="rtl">عاصمة البلد اللي اتولد فيها زين الدين زيدان هي</span> | <span dir="rtl">عاصمة الدولة التي ولد فيها زين الدين زيدان هي</span> | <span dir="rtl">باريس</span> |
| h23 | Nadia Comaneci (Onesti) → Romania → Bucharest | <span dir="rtl">عاصمة البلد اللي اتولدت فيها ناديا كومانتشي هي</span> | <span dir="rtl">عاصمة الدولة التي ولدت فيها ناديا كومانتشي هي</span> | <span dir="rtl">بوخارست</span> |
| h24 | Pope John Paul II (Wadowice) → Poland → Warsaw | <span dir="rtl">عاصمة البلد اللي اتولد فيها البابا يوحنا بولس الثاني هي</span> | <span dir="rtl">عاصمة الدولة التي ولد فيها البابا يوحنا بولس الثاني هي</span> | <span dir="rtl">وارسو</span> |
| h25 | Sadio Mane (Bambali) → Senegal → Dakar | <span dir="rtl">عاصمة البلد اللي اتولد فيها ساديو ماني هي</span> | <span dir="rtl">عاصمة الدولة التي ولد فيها ساديو ماني هي</span> | <span dir="rtl">داكار / دكار</span> |
| h26 | Roy Keane (Cork) → Ireland → Dublin | <span dir="rtl">عاصمة البلد اللي اتولد فيها روي كين هي</span> | <span dir="rtl">عاصمة الدولة التي ولد فيها روي كين هي</span> | <span dir="rtl">دبلن</span> |
| h27 | Michael Jackson (Gary, Indiana) → The United States → Washington | <span dir="rtl">عاصمة البلد اللي اتولد فيها مايكل جاكسون هي</span> | <span dir="rtl">عاصمة الدولة التي ولد فيها مايكل جاكسون هي</span> | <span dir="rtl">واشنطن</span> |
| h28 | Edinson Cavani (Salto) → Uruguay → Montevideo | <span dir="rtl">عاصمة البلد اللي اتولد فيها إدينسون كافاني هي</span> | <span dir="rtl">عاصمة الدولة التي ولد فيها إدينسون كافاني هي</span> | <span dir="rtl">مونتيفيديو</span> |
| h29 | Kofi Annan (Kumasi) → Ghana → Accra | <span dir="rtl">عاصمة البلد اللي اتولد فيها كوفي عنان هي</span> | <span dir="rtl">عاصمة الدولة التي ولد فيها كوفي عنان هي</span> | <span dir="rtl">أكرا</span> |
| h30 | Kevin De Bruyne (Drongen, Ghent) → Belgium → Brussels | <span dir="rtl">عاصمة البلد اللي اتولد فيها كيفين دي بروين هي</span> | <span dir="rtl">عاصمة الدولة التي ولد فيها كيفين دي بروين هي</span> | <span dir="rtl">بروكسل</span> |

## Companies → capital (10)

| id | Steps | Masri | MSA | Answer |
|---|---|---|---|---|
| h31 | Toyota (Toyota City) → Japan → Tokyo | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة تويوتا هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة تويوتا هي</span> | <span dir="rtl">طوكيو</span> |
| h32 | Huawei (Shenzhen) → China → Beijing | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة هواوي هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة هواوي هي</span> | <span dir="rtl">بكين</span> |
| h33 | Nokia (Tampere) → Finland → Helsinki | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة نوكيا هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة نوكيا هي</span> | <span dir="rtl">هلسنكي</span> |
| h34 | Volvo (Gothenburg) → Sweden → Stockholm | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة فولفو هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة فولفو هي</span> | <span dir="rtl">ستوكهولم</span> |
| h35 | Nestle (Vevey) → Switzerland → Bern | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة نستله هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة نستله هي</span> | <span dir="rtl">برن / بيرن</span> |
| h36 | Swarovski (Wattens) → Austria → Vienna | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة سواروفسكي هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة سواروفسكي هي</span> | <span dir="rtl">فيينا</span> |
| h37 | Adidas (Herzogenaurach) → Germany → Berlin | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة أديداس هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة أديداس هي</span> | <span dir="rtl">برلين</span> |
| h38 | BlackBerry (Waterloo, Ontario) → Canada → Ottawa | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة بلاك بيري هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة بلاك بيري هي</span> | <span dir="rtl">أوتاوا</span> |
| h39 | Philips (Eindhoven) → The Netherlands → Amsterdam | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة فيليبس هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة فيليبس هي</span> | <span dir="rtl">أمستردام</span> |
| h40 | Zara (A Coruna) → Spain → Madrid | <span dir="rtl">عاصمة البلد اللي اتأسست فيها شركة زارا هي</span> | <span dir="rtl">عاصمة الدولة التي تأسست فيها شركة زارا هي</span> | <span dir="rtl">مدريد</span> |

## Places → language (12)

| id | Steps | Masri | MSA | Answer |
|---|---|---|---|---|
| h41 | The Christ the Redeemer statue → Brazil → Portuguese | <span dir="rtl">لغة البلد اللي فيها تمثال المسيح الفادي هي</span> | <span dir="rtl">لغة الدولة التي يقع فيها تمثال المسيح الفادي هي</span> | <span dir="rtl">البرتغالية / البرتغالي</span> |
| h42 | Chichen Itza → Mexico → Spanish | <span dir="rtl">لغة البلد اللي فيها تشيتشن إيتزا هي</span> | <span dir="rtl">لغة الدولة التي تقع فيها تشيتشن إيتزا هي</span> | <span dir="rtl">الإسبانية / الإسباني</span> |
| h43 | The Eiffel Tower → France → French | <span dir="rtl">لغة البلد اللي فيها برج إيفل هي</span> | <span dir="rtl">لغة الدولة التي يقع فيها برج إيفل هي</span> | <span dir="rtl">الفرنسية / الفرنساوي</span> |
| h44 | The Colosseum → Italy → Italian | <span dir="rtl">لغة البلد اللي فيها الكولوسيوم هي</span> | <span dir="rtl">لغة الدولة التي يقع فيها الكولوسيوم هي</span> | <span dir="rtl">الإيطالية / الإيطالي</span> |
| h45 | The Forbidden City → China → Chinese / Mandarin | <span dir="rtl">لغة البلد اللي فيها المدينة المحرمة هي</span> | <span dir="rtl">لغة الدولة التي تقع فيها المدينة المحرمة هي</span> | <span dir="rtl">الصينية / الصيني</span> |
| h46 | Red Square → Russia → Russian | <span dir="rtl">لغة البلد اللي فيها الميدان الأحمر هي</span> | <span dir="rtl">لغة الدولة التي يقع فيها الميدان الأحمر هي</span> | <span dir="rtl">الروسية / الروسي</span> |
| h47 | The Parthenon → Greece → Greek | <span dir="rtl">لغة البلد اللي فيها معبد البارثينون هي</span> | <span dir="rtl">لغة الدولة التي يقع فيها معبد البارثينون هي</span> | <span dir="rtl">اليونانية / اليوناني</span> |
| h48 | Cappadocia → Turkey → Turkish | <span dir="rtl">لغة البلد اللي فيها كابادوكيا هي</span> | <span dir="rtl">لغة الدولة التي تقع فيها كابادوكيا هي</span> | <span dir="rtl">التركية / التركي</span> |
| h49 | The Pyramids of Giza → Egypt → Arabic | <span dir="rtl">لغة البلد اللي فيها أهرامات الجيزة هي</span> | <span dir="rtl">لغة الدولة التي تقع فيها أهرامات الجيزة هي</span> | <span dir="rtl">العربية / العربي</span> |
| h50 | Big Ben → The United Kingdom → English | <span dir="rtl">لغة البلد اللي فيها ساعة بيج بن هي</span> | <span dir="rtl">لغة الدولة التي تقع فيها ساعة بيج بن هي</span> | <span dir="rtl">الإنجليزية / الإنجليزي</span> |
| h51 | The city of Isfahan → Iran → Persian / Farsi | <span dir="rtl">لغة البلد اللي فيها مدينة أصفهان هي</span> | <span dir="rtl">لغة الدولة التي تقع فيها مدينة أصفهان هي</span> | <span dir="rtl">الفارسية / الفارسي</span> |
| h52 | The island of Phuket → Thailand → Thai | <span dir="rtl">لغة البلد اللي فيها جزيرة بوكيت هي</span> | <span dir="rtl">لغة الدولة التي تقع فيها جزيرة بوكيت هي</span> | <span dir="rtl">التايلاندية / التايلندية / التايلاندي</span> |

## People → language (5)

| id | Steps | Masri | MSA | Answer |
|---|---|---|---|---|
| h53 | Rembrandt → The Netherlands → Dutch | <span dir="rtl">لغة البلد اللي اتولد فيها رامبرانت هي</span> | <span dir="rtl">لغة الدولة التي ولد فيها رامبرانت هي</span> | <span dir="rtl">الهولندية / الهولندي</span> |
| h54 | Robert Lewandowski → Poland → Polish | <span dir="rtl">لغة البلد اللي اتولد فيها روبرت ليفاندوفسكي هي</span> | <span dir="rtl">لغة الدولة التي ولد فيها روبرت ليفاندوفسكي هي</span> | <span dir="rtl">البولندية / البولندي</span> |
| h55 | Zlatan Ibrahimovic → Sweden → Swedish | <span dir="rtl">لغة البلد اللي اتولد فيها زلاتان إبراهيموفيتش هي</span> | <span dir="rtl">لغة الدولة التي ولد فيها زلاتان إبراهيموفيتش هي</span> | <span dir="rtl">السويدية / السويدي</span> |
| h56 | Ho Chi Minh → Vietnam → Vietnamese | <span dir="rtl">لغة البلد اللي اتولد فيها هو تشي منه هي</span> | <span dir="rtl">لغة الدولة التي ولد فيها هو تشي منه هي</span> | <span dir="rtl">الفيتنامية / الفيتنامي</span> |
| h57 | Ferenc Puskas → Hungary → Hungarian | <span dir="rtl">لغة البلد اللي اتولد فيها فيرينتس بوشكاش هي</span> | <span dir="rtl">لغة الدولة التي ولد فيها فيرينتس بوشكاش هي</span> | <span dir="rtl">المجرية / الهنغارية / المجري</span> |

## Companies → language (3)

| id | Steps | Masri | MSA | Answer |
|---|---|---|---|---|
| h58 | BMW → Germany → German | <span dir="rtl">لغة البلد اللي اتأسست فيها شركة بي إم دبليو هي</span> | <span dir="rtl">لغة الدولة التي تأسست فيها شركة بي إم دبليو هي</span> | <span dir="rtl">الألمانية / الألماني</span> |
| h59 | Samsung → South Korea → Korean | <span dir="rtl">لغة البلد اللي اتأسست فيها شركة سامسونج هي</span> | <span dir="rtl">لغة الدولة التي تأسست فيها شركة سامسونج هي</span> | <span dir="rtl">الكورية / الكوري</span> |
| h60 | Sony → Japan → Japanese | <span dir="rtl">لغة البلد اللي اتأسست فيها شركة سوني هي</span> | <span dir="rtl">لغة الدولة التي تأسست فيها شركة سوني هي</span> | <span dir="rtl">اليابانية / الياباني</span> |

## Other accepted country names

Used only when scoring the first step (clue → country).

| Country | English | Arabic |
|---|---|---|
| The United Kingdom | the UK, Britain, Great Britain, England | <span dir="rtl">المملكة المتحدة، إنجلترا</span> |
| The United States | the US, the USA, America | <span dir="rtl">الولايات المتحدة</span> |
| The Netherlands | Holland | — |
| Saudi Arabia | — | <span dir="rtl">المملكة العربية السعودية</span> |
| Uruguay | — | <span dir="rtl">أوروغواي</span> |
| Hungary | — | <span dir="rtl">هنغاريا</span> |
| Thailand | — | <span dir="rtl">تايلند</span> |

## How the facts were chosen

- Drafted by an AI assistant from sentence patterns, then reviewed and approved by the project author.
- Language answers also accept the everyday form (answers.ar_everyday), such as الفرنساوي beside الفرنسية.
- country_aliases lists other accepted names for a country, used only to score hop1. Approved by the project author on 2026-12-15, before any model was run on these prompts (h01, the Suez fact, was already known from notebooks 07-09).
- Arabic spelling differences (hamza on alef, final ة/ه, final ا/ة, final ي/ى) are not listed: scoring code should accept them by rule.
- Every prompt stops just before the answer and has no trailing space. Diacritics are omitted.
- For capital questions the clue is never in the capital itself (see clue_is_in), which makes it less likely that the model answers from the two simply appearing together in text.
- Each answer is used once.
- Clue names are the same in MSA and Masri except for h02 (Petra) and h14 (Pisa), so the registers differ in grammar, not in names.
- Names with a hard g use the Egyptian spelling with ج in both registers.
- hop1 and hop2 ask each step on its own. A failed two-hop answer only says something about reasoning if the model knows both steps.
- For most language questions the answer echoes the country name (Russia -> Russian), so the second step is easier than for capitals. Report the two groups separately.
- Birthplaces and founding places refer to the present-day country.
- Countries and places were checked against Wikidata on 2026-12-15 (see the wikidata field).
- No model was run on these prompts while choosing them.

Each fact in the JSON also has its two single-step questions (`hop1` and `hop2`), the English sentence, a Buckwalter transliteration and a Wikidata id.

## How the models split the answers

Most Arabic answers are several tokens long, while most English ones are a single token. Counts are for each fact's first listed answer, with a leading space:

| Tokenizer | English answers that are one token | Arabic answers that are one token |
|---|---|---|
| Gemma-2-2B | 60 of 60 | 6 of 60 |
| Tiny Aya (Base and Earth) | 48 of 60 | 8 of 60 |

So the probability of one Arabic token cannot be compared with the probability of one English token. Damascus, Dakar and Dublin even share their first Arabic token in Gemma-2 (<span dir="rtl">د</span>). Score whole answers instead. `القاهرة`, the answer used in notebooks 07–09, is one of the few that is a single token in both models.
