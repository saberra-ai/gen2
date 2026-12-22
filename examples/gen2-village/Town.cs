using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Serialization;

public sealed class Resident {
    private static readonly string[] Names = ["Jun", "Fern", "Sage", "Ash", "Rin", "Eli", "Kit", "Mira", "Tan", "Uma"];
    private static readonly string[] Families = ["Moss", "Birch", "Holt", "Marsh", "Reed", "Bell", "Hill", "Pine", "Dell", "Finch"];
    private static readonly string[] Trades = ["Baker", "Beekeeper", "Potter", "Gardener", "Weaver"];
    public int Id { get; init; }
    public int Stock { get; set; } = 3;
    public int Deals { get; set; }
    public int Rumor { get; set; }
    public int Talks { get; set; }
    public string LastQuestion { get; set; } = "";
    public string LastReply { get; set; } = "";
    [JsonIgnore] public string Name => $"{Names[Id % 10]} {Families[Id / 10]}";
    [JsonIgnore] public int Makes => (Id + Id / 10) % 5;
    [JsonIgnore] public int Wants => (Makes + 1) % 5;
    [JsonIgnore] public string Trade => Trades[Makes];

    public string Prompt(string question) =>
        $"You are {Name}, a village {Trade}. Speak one short sentence in character. " +
        $"You sell {Town.Goods[Makes]}. Trades with visitor: {Deals}. Local news: {Town.News[Rumor]} " +
        $"Earlier you said: {LastReply}. Visitor: {question} /no_think";
}

public sealed class Town {
    public static readonly string[] Goods = ["bread", "honey", "clay", "herbs", "wool"];
    public static readonly string[] News = [
        "A silver trout swims under the north bridge.", "The miller found a map in an empty flour sack.",
        "Tiny bells ring at dusk in the orchard.", "A white fox sleeps under the old well.",
        "There is a blue lantern inside the beehive.", "Someone planted moonflowers by the creek.",
        "The south bridge hides a brass key.", "A lost barge carried a hundred red scarves.",
        "Ducks delivered a letter to the potter.", "A stone owl points toward the lost orchard."
    ];
    public Resident[] People { get; init; } = Enumerable.Range(0, 100)
        .Select(i => new Resident { Id = i, Rumor = i / 10 }).ToArray();
    public int Coins { get; set; } = 10;
    public int[] Bag { get; init; } = new int[5];
    public bool[] Heard { get; init; } = new bool[10];
    public int Carried { get; set; } = -1;

    public bool Buy(Resident person) {
        if (Coins < 2 || person.Stock == 0) return false;
        Coins -= 2;
        Bag[person.Makes]++;
        person.Stock--;
        person.Deals++;
        return true;
    }

    public bool Sell(Resident person) {
        if (Bag[person.Wants] == 0) return false;
        Bag[person.Wants]--;
        Coins += 3;
        person.Stock++;
        person.Deals++;
        return true;
    }

    public string Gossip(Resident person) {
        var news = person.Rumor;
        Heard[news] = true;
        if (Carried >= 0) person.Rumor = Carried;
        Carried = news;
        return News[news];
    }

    public void Save(string path) {
        File.WriteAllText(path + ".tmp", JsonSerializer.Serialize(this));
        File.Move(path + ".tmp", path, true);
    }

    public static Town Read(string path) {
        if (!File.Exists(path)) return new Town();
        var town = JsonSerializer.Deserialize<Town>(File.ReadAllText(path));
        if (town?.People?.Length != 100 || town.Bag?.Length != 5 || town.Heard?.Length != 10 ||
            town.Carried is < -1 or > 9 ||
            town.People.Where((p,i) => p == null || p.Id != i || p.Rumor is < 0 or > 9).Any())
            throw new InvalidDataException("Invalid Brookbell save");
        return town;
    }
}
