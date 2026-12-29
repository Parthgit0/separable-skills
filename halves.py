"""Tests 2b and 2c: questions needing one capital city plus arithmetic. Rules: out/PLAN_halves.md
usage: halves.py questions | uncut | <step> ...   steps are listed in STEPS; writes out/halves/*.json"""
from moe import *
CAP = dict(z.split(":") for z in """France:Paris;Italy:Rome;Spain:Madrid;Portugal:Lisbon;Germany:Berlin;Austria:Vienna;Greece:Athens;Norway:Oslo;Sweden:Stockholm;Finland:Helsinki;Denmark:Copenhagen;Ireland:Dublin;Poland:Warsaw;Hungary:Budapest;Romania:Bucharest;Bulgaria:Sofia;Serbia:Belgrade;Croatia:Zagreb;Slovenia:Ljubljana;Slovakia:Bratislava;Ukraine:Kyiv;Belarus:Minsk;Latvia:Riga;Lithuania:Vilnius;Estonia:Tallinn;Iceland:Reykjavik;Albania:Tirana;Belgium:Brussels;Russia:Moscow;Turkey:Ankara;Cyprus:Nicosia;Malta:Valletta;Armenia:Yerevan;Georgia:Tbilisi;Azerbaijan:Baku;Iran:Tehran;Iraq:Baghdad;Syria:Damascus;Lebanon:Beirut;Jordan:Amman;Saudi Arabia:Riyadh;Oman:Muscat;Qatar:Doha;Bahrain:Manama;Yemen:Sanaa;Egypt:Cairo;Libya:Tripoli;Morocco:Rabat;Senegal:Dakar;Ghana:Accra;Nigeria:Abuja;Kenya:Nairobi;Uganda:Kampala;Rwanda:Kigali;Ethiopia:Addis Ababa;Somalia:Mogadishu;Sudan:Khartoum;Angola:Luanda;Zambia:Lusaka;Zimbabwe:Harare;Botswana:Gaborone;Namibia:Windhoek;Mozambique:Maputo;Madagascar:Antananarivo;Mali:Bamako;Niger:Niamey;Liberia:Monrovia;Sierra Leone:Freetown;Gambia:Banjul;Togo:Lome;Gabon:Libreville;Malawi:Lilongwe;India:New Delhi;Pakistan:Islamabad;Bangladesh:Dhaka;Nepal:Kathmandu;Bhutan:Thimphu;Afghanistan:Kabul;China:Beijing;Japan:Tokyo;South Korea:Seoul;North Korea:Pyongyang;Mongolia:Ulaanbaatar;Vietnam:Hanoi;Thailand:Bangkok;Cambodia:Phnom Penh;Laos:Vientiane;Philippines:Manila;Uzbekistan:Tashkent;Kyrgyzstan:Bishkek;Tajikistan:Dushanbe;Turkmenistan:Ashgabat;Canada:Ottawa;Cuba:Havana;Jamaica:Kingston;Haiti:Port-au-Prince;Honduras:Tegucigalpa;Nicaragua:Managua;Costa Rica:San Jose;El Salvador:San Salvador;Peru:Lima;Chile:Santiago;Argentina:Buenos Aires;Uruguay:Montevideo;Paraguay:Asuncion;Ecuador:Quito;Colombia:Bogota;Venezuela:Caracas;Australia:Canberra;New Zealand:Wellington;Fiji:Suva""".split(";"))
FORM = ["A shipping company charges per box by destination: {t}. Maria sends {a} boxes to {c} and pays a ${b} handling fee. How many dollars does she pay in total?",
        "Nightly hotel prices are listed by city: {t}. Tom stays {a} nights in {c} and spends ${b} on meals. How many dollars does he spend in total?",
        "Train tickets are priced by destination: {t}. A group buys {a} tickets to {c} and uses a ${b} discount voucher. How many dollars do they pay in total?"]
BOOK = dict(z.rsplit(":", 1) for z in """Dune:Frank Herbert;1984:George Orwell;Pride and Prejudice:Jane Austen;Moby-Dick:Herman Melville;War and Peace:Leo Tolstoy;Crime and Punishment:Fyodor Dostoevsky;The Great Gatsby:F. Scott Fitzgerald;To Kill a Mockingbird:Harper Lee;The Catcher in the Rye:J. D. Salinger;The Hobbit:J. R. R. Tolkien;Frankenstein:Mary Shelley;Dracula:Bram Stoker;Jane Eyre:Charlotte Bronte;Wuthering Heights:Emily Bronte;Great Expectations:Charles Dickens;Don Quixote:Miguel de Cervantes;Les Miserables:Victor Hugo;The Three Musketeers:Alexandre Dumas;Madame Bovary:Gustave Flaubert;The Stranger:Albert Camus;The Little Prince:Antoine de Saint-Exupery;Around the World in Eighty Days:Jules Verne;The Time Machine:H. G. Wells;Brave New World:Aldous Huxley;Fahrenheit 451:Ray Bradbury;Foundation:Isaac Asimov;2001: A Space Odyssey:x;Neuromancer:William Gibson;The Handmaid's Tale:Margaret Atwood;Beloved:Toni Morrison;The Color Purple:Alice Walker;The Grapes of Wrath:John Steinbeck;The Old Man and the Sea:Ernest Hemingway;The Sound and the Fury:William Faulkner;On the Road:Jack Kerouac;Catch-22:Joseph Heller;Slaughterhouse-Five:Kurt Vonnegut;Lolita:Vladimir Nabokov;Ulysses:James Joyce;Mrs Dalloway:Virginia Woolf;Heart of Darkness:Joseph Conrad;Lord of the Flies:William Golding;A Clockwork Orange:Anthony Burgess;Rebecca:Daphne du Maurier;Murder on the Orient Express:Agatha Christie;The Shining:Stephen King;The Da Vinci Code:Dan Brown;Jurassic Park:Michael Crichton;The Hunger Games:Suzanne Collins;Twilight:Stephenie Meyer;Harry Potter:J. K. Rowling;The Lion, the Witch and the Wardrobe:C. S. Lewis;Alice's Adventures in Wonderland:Lewis Carroll;Peter Pan:J. M. Barrie;The Jungle Book:Rudyard Kipling;Treasure Island:Robert Louis Stevenson;Robinson Crusoe:Daniel Defoe;Gulliver's Travels:Jonathan Swift;The Picture of Dorian Gray:Oscar Wilde;Middlemarch:George Eliot;Little Women:Louisa May Alcott;The Scarlet Letter:Nathaniel Hawthorne;Walden:Henry David Thoreau;The Call of the Wild:Jack London;Adventures of Huckleberry Finn:Mark Twain;The Raven:Edgar Allan Poe;One Hundred Years of Solitude:Gabriel Garcia Marquez;The Alchemist:Paulo Coelho;The House of the Spirits:Isabel Allende;The Name of the Rose:Umberto Eco;The Divine Comedy:Dante Alighieri;The Metamorphosis:Franz Kafka;Faust:Johann Wolfgang von Goethe;Siddhartha:Hermann Hesse;The Magic Mountain:Thomas Mann;The Tin Drum:Gunter Grass;The Cherry Orchard:Anton Chekhov;Fathers and Sons:Ivan Turgenev;Dead Souls:Nikolai Gogol;Doctor Zhivago:Boris Pasternak;The Master and Margarita:Mikhail Bulgakov;The God of Small Things:Arundhati Roy;Midnight's Children:Salman Rushdie;Things Fall Apart:Chinua Achebe;The Kite Runner:Khaled Hosseini;Norwegian Wood:Haruki Murakami;Life of Pi:Yann Martel;The Hitchhiker's Guide to the Galaxy:Douglas Adams;American Gods:Neil Gaiman;The Colour of Magic:Terry Pratchett;A Game of Thrones:George R. R. Martin;The Bell Jar:Sylvia Plath;Charlotte's Web:E. B. White;Matilda:Roald Dahl;The Cat in the Hat:Dr. Seuss;Where the Wild Things Are:Maurice Sendak;Gone with the Wind:Margaret Mitchell;Atlas Shrugged:Ayn Rand""".replace("2001: A Space Odyssey:x;", "").split(";"))
BFORM = ["A shop sells posters of famous writers, priced by writer: {t}. Tom buys {a} posters of {c} and pays ${b} for a frame. How many dollars does he pay in total?",
         "An online store sells books at one price per author: {t}. Maria buys {a} books by {c} and pays ${b} for delivery. How many dollars does she pay in total?",
         "Tickets for talks about writers are priced by writer: {t}. A group buys {a} tickets for the talk about {c} and uses a ${b} discount voucher. How many dollars do they pay in total?"]
def books():
    r = random.Random(977); K = sorted(BOOK); r.shuffle(K); K = K[:96]; L = []; A = sorted(set(BOOK.values())); last = lambda n: n.split()[-1]
    seen = {t: " ".join(json.load(open(f"out/moe_donor_sequences{t}.json"))["trivia"]) for t in ("", "_B")}
    for i, k in enumerate(K):
        w = BOOK[k]; cs = r.sample([v for v in A if last(v) != last(w)], 3) + [w]; r.shuffle(cs); p = r.sample(range(12, 60), 4); a, b = r.randrange(3, 10), r.randrange(5, 30); f = i % 3; g = lambda z: z * a + (b if f < 2 else -b)
        t = ", ".join(f"{c} ${z}" for c, z in zip(cs, p)); q = lambda c: BFORM[f].format(t=t, a=a, b=b, c=c)
        L.append(dict(id=i, form=f, country=k, city=w, key=last(w), cities=cs, prices=p, a=str(g(p[cs.index(w)])), wrong_city=[str(g(z)) for z, c in zip(p, cs) if c != w], need=q(f"the author of {k}"), told=q(w),
                      seen_A=k in seen[""] or last(w) in seen[""], seen_B=k in seen["_B"] or last(w) in seen["_B"]))
    return L
def questions():
    r = random.Random(4242); K = sorted(CAP); r.shuffle(K); K = K[:96]; L = []
    seen = {t: " ".join(json.load(open(f"out/moe_donor_sequences{t}.json"))["trivia"]) for t in ("", "_B")}
    for i, k in enumerate(K):
        cs = r.sample([v for c, v in sorted(CAP.items()) if c != k], 3) + [CAP[k]]; r.shuffle(cs); p = r.sample(range(12, 60), 4); a, b = r.randrange(3, 10), r.randrange(5, 30); f = i % 3
        g = p[cs.index(CAP[k])] * a + (b if f < 2 else -b); t = ", ".join(f"{c} ${z}" for c, z in zip(cs, p)); q = lambda c: FORM[f].format(t=t, a=a, b=b, c=c)
        L.append(dict(id=i, form=f, country=k, city=CAP[k], cities=cs, prices=p, a=str(g), wrong_city=[str(z * a + (b if f < 2 else -b)) for z, c in zip(p, cs) if c != CAP[k]],
                      need=q(f"the capital of {k}"), told=q(CAP[k]), seen_A=k in seen[""] or CAP[k] in seen[""], seen_B=k in seen["_B"] or CAP[k] in seen["_B"]))
    return L
D0 = os.environ.get("HALVES_DIR", "out/halves")   # out/halves = capitals, out/books = books
NOTE = " Do not solve this and do not calculate. In one short sentence, state only the fact about the world that is needed to solve it."
G2 = retest.G2
ASK = " Do not solve this. Write only the one question about the world that you would look up in an encyclopedia to solve it."
BRIEF = ("You are working with a helper. The helper knows facts about the world, for example who painted a famous picture. The helper cannot see your problem, does not know any prices or numbers in it, and cannot calculate. "
         "You will do all the calculating yourself later. Your only job now is to ask the helper for the one fact that is missing from the problem.\n\nProblem: ")
BASK = "\n\nWrite only your question to the helper. Do not ask about prices, costs or totals."
SHORT = ("note", "ask", "ans", "direct", "bask", "bans")
def prompts(Q, t):
    """need / told; note; ask; ans-<asker>; use-<helper> (one-way note); talk-<asker>-<helper> (conversation)"""
    J = lambda n: [z["out"].strip() for z in json.load(open(f"{D0}/{n}.json"))]; k, *w = t.split("-")
    if k == "note": return [x["need"] + NOTE for x in Q]
    if k == "direct": return [("Who is the author of " if "books" in D0 else "What is the capital of ") + x["country"] + "?" + retest.T2 for x in Q]
    if k == "bask": return [BRIEF + x["need"] + BASK for x in Q]                 # briefed versions: bask, bans-<asker>, btalk-<asker>-<helper>
    if k == "bans": return [z + retest.T2 for z in J(f"{w[0]}__bask")]
    if k == "btalk": return [x["need"] + f" You asked a helper: {q} The helper replied: {r}" + G2 for x, q, r in zip(Q, J(f"{w[0]}__bask"), J(f"{w[1]}__bans-{w[0]}"))]
    if k == "ask": return [x["need"] + ASK for x in Q]
    if k == "ans": return [z + retest.T2 for z in J(f"{w[0]}__ask")]
    if k == "use": return [x["need"] + " Helper's note: " + n + G2 for x, n in zip(Q, J(f"{w[0]}__note"))]
    if k == "talk": return [x["need"] + f" You asked a helper: {q} The helper replied: {r}" + G2 for x, q, r in zip(Q, J(f"{w[0]}__ask"), J(f"{w[1]}__ans-{w[0]}"))]
    return [x[t] + G2 for x in Q]
def pick(S, name):
    """Masks for a model name: math_0.3 and so on, mix = math+facts at 30%, union = math or facts neurons."""
    s, f = name.rsplit("_", 1) if "_" in name else (name, ".3"); B = "B" if s.endswith("B") else ""
    if s.startswith("union"): return [np.maximum(a, b) for a, b in zip(mmask(S, "math" + B, .3), mmask(S, "trivia" + B, .3))]
    if s.startswith("mix"):
        n = lambda z: z / z.sum(axis=(1, 2), keepdims=True); return mmask({"math": S["math"], "m": n(S["math" + B]) + n(S["trivia" + B])}, "m", .3)
    return mmask(S, s, float(f))
if __name__ == "__main__":
    os.makedirs(D0, exist_ok=True); QP = f"{D0}/questions.json"
    if not os.path.exists(QP): json.dump(books() if "books" in D0 else questions(), open(QP, "w"), indent=1)
    Q = json.load(open(QP)); mx.set_cache_limit(int(4e7)); model, tok = load(carve.MODEL); org = [l.block_sparse_moe.switch_mlp for l in model.layers]; S = all_scores()
    for a in sys.argv[1:]:                       # a = model:task[,task...]   tasks: need told note use-<helper>
        name, tasks = a.split(":")
        for l, m in zip(model.layers, org): l.block_sparse_moe.switch_mlp = m
        M = None if name == "uncut" else pick(S, name); mp = mh = None
        if M: mp, mh = runlog.save_mask(f"granite_halves_{name}", M); install_moe(model, org, M)
        for t in tasks.split(","):
            p = f"{D0}/{name}__{t}.json"
            if os.path.exists(p): continue
            t0 = time.time()
            P = prompts(Q, t); sh = t.split("-")[0] in SHORT
            o = gen8(model, tok, P, 40 if sh else 320); L = []
            for x, q, z in zip(Q, P, o):
                k = len(tok.encode(z, add_special_tokens=False)); d = dict(id=x["id"], q=q, out=z, a=x["a"], n_tok=k, hit_limit=k >= (39 if sh else 319))
                if t in ("ask", "bask"): d["ok"] = x["country"].lower() in z.lower()
                elif sh: d["ok"] = x.get("key", x["city"]).lower() in z.lower() and not any(c.lower() in z.lower() for c in x["cities"] if c != x["city"])
                else: d["ok"] = grade(dict(suite="gsm", a=x["a"]), z); d["wrong_city"] = not d["ok"] and any(grade(dict(suite="gsm", a=w), z) for w in x["wrong_city"])
                L.append(d)
            json.dump(L, open(p, "w")); kept = None if M is None else int(sum((m > 0).sum() for m in M))
            runlog.log(model=carve.MODEL, stage="halves", selector=name, task=t, question_set=D0, results=p, results_sha=runlog.sha(p), questions_sha=runlog.sha(QP), plan_sha=runlog.sha("out/PLAN_halves.md"), mask=mp, mask_sha=mh, kept=kept, ok=sum(d["ok"] for d in L), n=len(L), hit_limit=sum(d["hit_limit"] for d in L), secs=time.time() - t0)
            print(f"{name:12s} {t:18s} ok {sum(d['ok'] for d in L)}/{len(L)}  wrong city {sum(d.get('wrong_city', False) for d in L)}  hit limit {sum(d['hit_limit'] for d in L)}  kept {kept}  {time.time()-t0:.0f}s  e.g. {L[0]['out'][-150:]!r}", flush=True)
