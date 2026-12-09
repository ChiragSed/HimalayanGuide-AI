"""Editable planning allowances in NPR; see README.md for sources and scope.

These are domestic adult estimates, not live quotes. Only the explicitly cited
operator prices are observed tariffs; other values are project assumptions.
"""

RATE_VERSION = "2026-09-30.1"
RATES_REVIEWED_ON = "2026-09-30"

ROOM_PER_NIGHT = {"budget": 1000, "standard": 2200, "luxury": 8000}
FOOD_PER_DAY = {"budget": 800, "standard": 1400, "luxury": 3000}
LOCAL_TRANSPORT_PER_DAY = {"budget": 150, "standard": 350, "luxury": 1000}
TREK_ROOM_PER_NIGHT = {"budget": 800, "standard": 1200, "luxury": 2000}
SIGHTSEEING_PER_DAY = {
    "Adventure": 150,
    "Culture": 200,
    "Family": 150,
    "Luxury": 200,
    "Nature": 100,
    "Religious": 100,
    "Trekking": 0,
    "Wildlife": 150,
}

# One activity session per stay, only if its tag appears in the generated plan.
# The rafting/safari values are activity allowances, not all-inclusive packages.
ACTIVITY_ALLOWANCES = {
    "boating": 600,
    "cable car": 850,  # Chandragiri's published Nepalese adult return rate.
    "guided safari": 2500,
    "rafting": 2500,
    "bungee jumping": 8000,  # The Cliff's published rate; other sites are estimates.
}
PRIVATE_ROUTE_GUIDE_PER_DAY = 3000
ROUTE_PERMIT_ALLOWANCE = 1000

# Return access from Kathmandu per domestic adult. Valley visits rely on the
# separate local transport line. Mountain values include trailhead transfers.
# Names are used instead of ID ranges, so custom catalogs cannot misassign IDs.
ACCESS_GROUPS = (
    (
        0,
        "local travel within Kathmandu Valley",
        (
            "Kathmandu Durbar Square",
            "Patan Durbar Square",
            "Bhaktapur Durbar Square",
            "Boudhanath Stupa",
            "Swayambhunath",
            "Pashupatinath Temple",
            "Changu Narayan Temple",
            "Kirtipur",
            "Bungamati",
            "Godawari Botanical Garden",
            "Chandragiri Hills",
            "Shivapuri Nagarjun National Park",
            "Sundarijal",
        ),
    ),
    (
        800,
        "return road transfer to the valley outskirts",
        ("Nagarkot", "Dhulikhel", "Namobuddha", "Panauti", "Kakani"),
    ),
    (1800, "return road travel", ("Daman",)),
    (
        3000,
        "return Kathmandu-Pokhara tourist bus",
        (
            "Pokhara Lakeside",
            "Phewa Lake",
            "Begnas Lake",
            "Sarangkot",
            "World Peace Pagoda",
        ),
    ),
    (2800, "return bus and local connection", ("Bandipur",)),
    (2000, "return bus travel", ("Gorkha Durbar", "Chitwan National Park")),
    (3800, "return bus travel", ("Tansen",)),
    (3600, "return bus travel", ("Lumbini",)),
    (2600, "return bus travel", ("Janakpur",)),
    (
        4000,
        "return bus and local connection",
        ("Ilam", "Kanyam", "Shree Antu", "Kushma"),
    ),
    (3000, "return bus travel", ("Dharan",)),
    (3200, "return road travel", ("Halesi Mahadev",)),
    (7000, "return bus and shared trailhead transfer", ("Pathibhara Devi Temple",)),
    (
        20000,
        "Lukla return flight and airport-transfer allowance",
        ("Everest Base Camp", "Gokyo Lakes", "Namche Bazaar", "Tengboche Monastery"),
    ),
    (
        6000,
        "return bus and shared trailhead transfer",
        (
            "Annapurna Base Camp",
            "Annapurna Circuit",
            "Ghorepani and Poon Hill",
            "Ghandruk",
            "Mardi Himal Trek",
            "Manaslu Circuit",
        ),
    ),
    (
        4000,
        "return bus and shared trailhead transfer",
        ("Langtang Valley", "Gosaikunda"),
    ),
    (12000, "return bus and shared jeep allowance", ("Upper Mustang", "Muktinath")),
    (7000, "return bus and shared trailhead transfer", ("Tilicho Lake",)),
    (6000, "return bus travel", ("Bardiya National Park",)),
    (3500, "return bus travel", ("Koshi Tappu Wildlife Reserve",)),
    (6500, "return bus travel", ("Shuklaphanta National Park",)),
    (35000, "remote flight and road-transfer allowance", ("Rara Lake",)),
    (40000, "remote flight and trailhead-transfer allowance", ("Phoksundo Lake",)),
    (10000, "return bus and shared trailhead transfer", ("Khaptad National Park",)),
    (1600, "return road travel", ("Trishuli River at Charaudi",)),
    (2500, "return road travel", ("Bhote Koshi Valley",)),
)
ACCESS_ALLOWANCES = {
    name: (amount, description)
    for amount, description, names in ACCESS_GROUPS
    for name in names
}

# Source links are preserved with every estimate through the rate version and
# the budget guide. The calculator itself performs no network requests.
SOURCES = {
    "bus": "https://www.yatranepal.com/transportation-vehicle-booking/tourist-bus-service-in-nepal",
    "budget_rooms": "https://1500rs.com/hotels-in-pokhara",
    "resort_rooms": "https://rsr.com.np/tariff/",
    "meals": "https://360-lakefront.com/menu",
    "cable_car": "https://www.chandragirihills.com/cable-car-ride/",
    "bungy": "https://thecliffnepal.com/",
    "rafting": "https://www.nepalriverrunner.com/river/trishuli-river-rafting/",
    "park": "https://chitwannationalpark.gov.np/pages/citizen-charter/",
}
