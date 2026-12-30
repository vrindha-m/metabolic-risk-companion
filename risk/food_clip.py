"""Zero-shot food naming with CLIP (free, runs locally). Picks the closest name from FOODS."""
MODEL = "openai/clip-vit-base-patch32"
# G = good choice, M = eat in moderation, L = limit
FOODS = {
    'G': 'idli|chappati|puttu|idiyappam|upma|oats porridge|ragi porridge|rice gruel kanji|dhokla|sambar|dal curry|green gram curry|chickpea curry|avial|thoran|olan|vegetable salad|boiled egg|fish curry|grilled fish|chicken tandoori|sprouts|curd|buttermilk|banana|apple|orange|mango|grapes|watermelon|papaya|pineapple|mixed fruit bowl|nuts|masala bhindi|rasam|vegetable soup|ragi puttu|wheat puttu|kadala curry|fish molee|koottu curry|cherupayar thoran|cheera thoran|kappa and fish curry|pathiri|chicken soup',
    'M': 'dosa|masala dosa|appam|white rice|matta rice|Kerala sadya meal|vegetable biryani|chicken biryani|curd rice|lemon rice|fried rice|chicken curry|beef curry|egg curry|egg omelette|vegetable curry|paneer curry|kadai paneer|dal makhani|pav bhaji|kathi roll|uttapam|poha|pasta|noodles|sandwich|bread|north Indian thali|momos|shawarma|milk|tea|coffee|fruit juice|chicken mandi|beef mandi|mutton mandi|kuzhi mandi|al faham chicken|Malabar biryani|beef biryani|mutton biryani|egg biryani|fish biryani|ghee rice|kappa tapioca|kappa biryani|fish curry meals|erissery|pulissery|kaalan|puli inji|mango pickle|mutton curry|duck curry|prawn curry|crab curry|squid roast|chicken stew|vegetable stew|egg roast|tomato rice|tamarind rice|khichdi|pongal|rava dosa|neer dosa|paneer butter masala|palak paneer|aloo gobi|rajma|naan|roti|paratha|aloo paratha|thepla|litti chokha|misal pav|kulcha',
    'L': 'parotta|poori|chole bhature|beef fry|fried chicken|fish fry|butter chicken|samosa|vada pav|medu vada|parippu vada|pazham pori banana fritters|pakora|pani puri|french fries|potato chips|banana chips|pizza|burger|cake|pastry|donut|ice cream|chocolate|biscuits|gulab jamun|jalebi|rasgulla|ladoo|payasam|halwa|gajar halwa|ghevar|kofta|soft drink|broasted chicken|chicken 65|chilli chicken|porotta and beef|neyyappam|unniyappam|achappam|kozhalappam|sukhiyan|ela ada|kozhukkatta|ada pradhaman|palada payasam|Kozhikode halwa|chicken puffs|egg puffs|cutlet|kachori|bhel puri|sev puri|bhatura|medhu pakoda|mysore pak|barfi|kheer|rabri|sandesh|modak',
}
TIPS = {"G": ("Good choice", "Generally a good choice. Keep oil, salt and added sugar low."),
        "M": ("Eat in moderation", "Watch the portion and add more vegetables."),
        "L": ("Limit this", "Often high in oil, sugar, salt or refined flour. Have it rarely.")}
RATING = {name: k for k, names in FOODS.items() for name in names.split("|")}
NOT_FOOD = ["a person", "a document with text", "a room", "an animal", "a vehicle"]
_cache = {}


def _load():
    if not _cache:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        model = CLIPModel.from_pretrained(MODEL, use_safetensors=True).eval()
        proc = CLIPProcessor.from_pretrained(MODEL)
        names = list(RATING) + NOT_FOOD
        texts = [f"a photo of {n}, a type of food" for n in RATING] + [f"a photo of {n}" for n in NOT_FOOD]
        with torch.no_grad():
            t = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True))
        _cache.update(model=model, proc=proc, names=names, text=t / t.norm(dim=-1, keepdim=True))
    return _cache


def classify(img, top=3):
    """[(name, probability)] best first, for a PIL RGB image."""
    import torch
    c = _load()
    with torch.no_grad():
        v = c["model"].get_image_features(**c["proc"](images=img, return_tensors="pt"))
        v = v / v.norm(dim=-1, keepdim=True)
        probs = torch.softmax(c["model"].logit_scale.exp() * v @ c["text"].T, dim=1)[0]
    vals, idx = probs.topk(top)
    return [(c["names"][i], p) for p, i in zip(vals.tolist(), idx.tolist())]
