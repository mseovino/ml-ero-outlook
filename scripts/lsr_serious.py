"""Is a flood report "serious"? (VALIDATION 250; used by PP v5.4.) Flood water, mud or debris put people in danger (rescued,
evacuated, trapped, displaced, hurt, missing, killed) or got inside homes or businesses. A car crash or falling rocks alone do not count.
Same meaning as the v5.3 class (people rescued, evacuated,
trapped, hurt, missing or killed; the same few wordings for water in homes or businesses), without matches on negations, place and
agency names or objects, and with other wordings for people swept away, pulled out or displaced.
serious(remark, homes=True) also counts every other wording of flooded homes / businesses: a wider definition, measured only.
    python -m scripts.lsr_serious   runs the examples below."""
import re

X = re.I
WORD = r"(injur\w*|fatal\w*|casualt\w*|deaths?|dead|died|rescu\w*|evacuat\w*|trapped|missing)"
HW = (r"(homes?|houses?|residences?|apartments?( buildings?| complex\w*)?|business(es)?|buildings?|dwellings?|mobile homes?|trailers?|"
      r"schools?|hospitals?|church(es)?|stores?|restaurants?|structures?|units?)")
# ---- text removed before looking for serious words
FALSE = [re.compile(p, X) for p in (
    rf"\b(no|non|not|nor|without|zero|neither)\b[\s-]*(\w+[\s,/-]+){{0,4}}?{WORD}( or \w+)?",
    rf"\b(no|not|without|didn'?t|hasn'?t|has not)\b (\w+ ){{0,3}}?(water|flood\w*) (\w+ )?(entered|entering|in|into|inside) (\w+ ){{0,2}}{HW}",
    r"(unknown|unsure|unclear|not know|not indicate|unable|not sure)\W+(\w+\W+){0,2}?(if|whether|where)\W+(\w+\W+){0,4}?(trapped|injured|rescue\w*|missing|evacuat\w*)",
    r"(injur\w*|trapped|fatalities)\W+(\w+\W+){0,3}?unknown|unknown (injur\w*|fatal\w*)",
    r"(car|vehicle|truck|van)\W+(\w+\W+){0,3}?trapped\W+(\w+\W+){0,6}?(without|no) (people|one|occupants?|driver)",
    r"\bdead[\s-]?end|\bdead (tree|batter|shrub|goat|animal|fish|cattle|cow|deer|livestock)\w*|body of water|body shop",
    r"(asphalt|pavement|lanes?|road\w*|black ?top|bridge|shoulder|culvert|concrete)\W+(\w+\W+){0,4}?missing|missing\W+(\w+\W+){0,3}?(asphalt|pavement|road\w*|sign\w*|manhole|section|guard\w*|word)",
    r"death valley|deatherage|\bdead (river|creek|creak|run|colt|man'?s?|horse|indian|sea)\b|deadhorse|\brescue,? (ca|california|street|st|road|rd|ave|avenue|lane|ln|drive)\b",
    r"\bfire\s*(dept\.?|department|district)?\s*(and|&|/|-)?\s*rescue\b(?! (of|from|in progress|under ?way|ongoing|operation))",
)]
STOCK = re.compile(rf"\b(cattle|cows?|livestock|horses?|goats?)\b (\w+ ){{0,2}}{WORD}", X)
PEOPLE = re.compile(r"\b(people|persons?|adults?|child\w*|campers?|residents?|drivers?|occupants?|motorists?|man|men|woman|women|famil\w*)\b", X)
# ---- serious words
S2 = re.compile(r"rescu|evacuat|trapped|fatal|\bdied\b|\bdeaths?\b|\bdead\b|drown|\bbody\b|injur|missing|\bkilled\b|\bperished\b|\brecued\b|\bhoisted\b|airlift|"
                r"(water|flood\w*) (entered|entering|in|into|inside) (a |the |at least one |several |multiple |numerous |some |\d+ )?(residential (?=\w))?((lowest|first|ground|bottom|lower) (floor|level) of (an? |the )?)?(homes?|houses?|residential facility|"
                r"residenc\w+|business(es)?|buildings?|structures?|apartments?)\b(?! (parking|street|road|area))|homes? (were |was )?flooded|"
                r"flooded (homes?|houses?|business(es)?|buildings?)\b(?! parking)|"
                r"(driver|occupant|passenger|infant|child|vehicle|van|car|truck)s?\b[^.]{0,60}\bunable to get out|"
                r"(stuck|stranded) inside (of )?(their|the|a|his|her) (\w+ )?(vehicle|car|truck|van|home|house|trailer)|homes (\w+ ){0,4}(water damage|damaged)", X)
WHO = r"(person|people|persons|man|woman|men|women|child(ren)?|boy|girl|drivers?|hikers?|motorists?|occupants?|passengers?|residents?|campers?|students?)"
MORE = [re.compile(p, X) for p in (
    rf"\b{WHO}\W+(\w+\W+){{0,3}}?(swept|washed|carried) (away|off|down\w*)",                                        # people swept away
    rf"\b{WHO}\W+(\w+\W+){{0,2}}?(pulled|plucked|saved) from|\bpulled (\w+ ){{0,3}}{WHO} from",                     # pulled out
    rf"\b{WHO}\W+(\w+\W+){{0,3}}?(stranded|stuck|clinging)\W+(\w+\W+){{0,2}}?(on|atop) (\w+ ){{0,3}}?(roof|top|cars?|vehicles?|trees?)\b",
    rf"\b(famil\w+|{WHO})\W+(\w+\W+){{0,2}}?displaced|displaced from",
)]
VERB = r"(flooded|inundated|under ?water|taking on water|filled with water|flood)"
HOME = [re.compile(p, X) for p in (
    rf"\b(water|flood\w*|mud\w*)\b (\w+ ){{0,2}}?(entered|entering|enters|in|into|inside|inundat\w*) (\w+[ ,]+){{0,3}}?{HW}\b(?! (parking|park rd|street|road|area))",
    rf"\b{HW}((,? and |, | or |/){HW})*( were| was| are| is| being| have been| has been| reported| reportedly| also)* {VERB}\b",
    rf"\b(flooded|inundated|flooding( of| in)?|damaged?( to)?) (\w+ ){{0,2}}?{HW}\b(?! (parking|street|road|area|rd|st|and road))",
)]
BASEMENT = re.compile(r"\b(\w+ )?basements?\b", X)
NEAR = re.compile(rf"(near\w*|next to|behind|in front of|outside|around|approaching|close to|by|along|surround\w*) (\w+ ){{0,3}}?{HW}\b", X)
CANNED = re.compile(r"mping", X)     # crowd-sourced category text, not a described report


def clean(t):
    for f in FALSE:
        t = f.sub(" | ", t)
    return t if PEOPLE.search(t) else STOCK.sub(" | ", t)


HURT = re.compile(r"\b(fatal\w*|died|deaths?|dead|injur\w*|killed|missing)\b", X)
CRASH = re.compile(r"collision|collided|\bcrash|hydroplan|spun out|rock ?slides?|rock ?falls?|rocks on", X)     # not the water itself
OLD = re.compile(r"rescu|evacuat|trapped|fatal|death|\bdead\b|injur|missing", X)


def why(remark, homes=False):
    """'' (not serious), or the first reason."""
    raw = re.sub(r"\s+", " ", remark or "")
    t = clean(raw)
    m = S2.search(HURT.sub(" ", t) if CRASH.search(t) else t)     # hurt in a crash or by rocks: needs another serious word
    if m:
        return m.group(0).lower()
    for r in MORE:
        m = r.search(t)
        if m:
            return "people: " + m.group(0).lower()
    if re.search(r"escape (the )?flood ?waters?\b", raw, X):
        return "people: escape flood"
    if CANNED.search(t) or not (homes or OLD.search(raw)):     # v5.3 counted it: keep it when homes were flooded or damaged
        return ""
    h = NEAR.sub(" | ", BASEMENT.sub(" | ", t))
    for r in HOME:
        m = r.search(h)
        if m:
            return "homes: " + m.group(0).lower()
    return ""


def serious(remark, homes=False):
    return why(remark, homes) != ""


MANY = r"(multiple|several|numerous|many|various|dozens?( of)?|hundreds?( of)?|over \d+|at least [2-9]|[2-9]|[1-9]\d{1,2}|two|three|four|five|six|seven|eight|nine|ten)"
SEVERAL = [re.compile(p, X) for p in (
    rf"\b{MANY} (\w+[ -]){{0,3}}?(rescues|evacuations|homes|houses|residences|businesses|buildings|structures|apartments|mobile homes)\b",
    r"\brescues\b|\bevacuations\b",
    r"\b(flooded|inundated|entered|entering|into|inside|water in|flooding in|flooding of) (\w+ ){0,2}?(homes|houses|residences|businesses)\b",
    r"\b(homes|houses|residences|businesses) (\w+ ){0,2}?(flooded|inundated|evacuated|damaged)\b",
    r"\b(residents|campers|campground|neighbou?rhood|community|town|village|subdivision|park)\b[^.]{0,40}\b(evacuated|evacuating)\b|\bevacuat\w+ (of |for )?(\w+ ){0,2}?(residents|campers|campground|neighbou?rhood|community|town|village|subdivision)\b",
    r"\*\*\* ([3-9]|[1-9]\d+) (fatal|inj)",
    r"\b([1-9]\d+|dozens( of)?) (\w+ ){0,2}?(people|persons|individuals|residents|campers|hikers|children|adults)\b[^.]{0,30}\b(rescued|evacuated|trapped|cut off)\b",
)]


def several(remark):
    """A serious report that describes more than one rescue or home, an evacuation, ten or more people rescued, or three or more killed or hurt (draft PP v5.5, VALIDATION 293)."""
    t = clean(re.sub(r"\s+", " ", remark or ""))
    return serious(remark) and any(r.search(t) for r in SEVERAL)


YES = ("MULTIPLE PEOPLE HAVE BEEN HOISTED.", "AT LEAST ONE DOZEN HOMES FLOODED IN HOLLY LOOP SUBDIVISION.",
       "eleven adults, one infant, five dogs and a horse were all rescued. No injuries reported.", "Multiple houses flooded. No water rescues reported.",
       "Water rescue in progress", "Media report of a person swept off a bridge by flood waters.", "Party stuck inside their vehicle.",
       "VAN STUCK IN FLOWING WATER. INJURIES UNKNOWN. DRIVER UNABLE TO GET OUT.", "REPORTS OF WATER INSIDE RESIDENTIAL STRUCTURES.", "Swift water rescue for unknown number of individuals", "three homes damaged due to flooding. There were no injuries.",
       "Campers and livestock evacuated from Morgan County Fair due to flooding.", "Fire Rescue performed two water rescues",
       "Mark West Springs Road has a hard closure, 7-10 water rescue events so far", "*** 1 FATAL *** Driver swept away")
NO = ("NO INJURIES", "Traffic collision with no injuries", "Cattle injured. Cattle being evacuated", "vehicle stuck at the dead end of Lopes Ave",
      "Every road in Death Valley National Park is closed", "Volusia County Fire Rescue reports road closures", "Report of 2 feet of asphalt missing",
      "HOME WAS SURROUNDED BY WATER BUT DID NOT HAVE WATER ENTERING THE HOME", "NO WATER IN HOUSES.", "Street flooding per fire dept/rescue.",
      "A car is trapped in the water with no people inside", "Roadway flooding near the house on Main", "Unknown if people are trapped", "15 dead goats reported", "*** 2 FATAL *** Rock slide near the intersection killed two people.",
      "*** 1 INJ *** Roadway flooding on Highway 101 caused solo car crash.",
      "NUMEROUS ROADWAYS WERE REPORTED AS FLOODED IN HOMEWOOD.", "Flooding in residential areas.", "Honeysuckle Avenue flooded and residents are unable to get out.", "WATER NEARING BASE OF HOUSE, FIRE AND RESCUE SENT TO INVESTIGATE.",
      "Report of flooded basement on 5th", "Report from mPING: Homes or buildings filled with water.")

MORE_THAN_ONE = ("Numerous homes flooded with water flowing down mainstreet.", "Multiple water rescues along the Rio Ruidoso.", "At least 6 homes flooded in Cornville.",
                 "Residents of Cherokee Mobile home village are being evacuated.", "*** 5 FATAL *** Sheriff reports 5 deceased in wash", "Around 50 individuals were air evacuated from the Phantom Ranch area")
ONE = ("6 contractors rescued due to high water running over Forest Road 129.", "One individual rescued on Alamo Wash.", "A FEW PEOPLE WERE EVACUATED FROM A HOME THAT FLOODED",
       "SWIFT WATER RESCUE OF 2 VEHICLES STUCK IN WASH", "Flooding inside a home in Viewpoint neighborhood.", "Swift water rescue for 5 individuals trapped in car at milepost 5")

if __name__ == "__main__":
    bad = [("should be serious", t) for t in YES if not serious(t)] + [("should not be", t, why(t)) for t in NO if serious(t)] + [("should be several", t) for t in MORE_THAN_ONE if not several(t)] + [("should be one", t) for t in ONE if several(t)]
    print("examples:", len(YES) + len(NO) + len(MORE_THAN_ONE) + len(ONE), "wrong:", len(bad), *bad, sep="\n  ")
