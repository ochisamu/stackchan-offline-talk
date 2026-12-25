"""Original synthetic smoke-test corpus, NOT a Japanese language pretraining set.

Split by independently authored question wording, not by random augmented rows.
Validation answers are intentionally shared: this tests paraphrases within known
intents, not unseen knowledge or open-domain conversation. The original examples are MIT-licensed (licenses/MIT-ikai.txt).
"""
import unicodedata

# intent, train questions, held-out questions, acceptable replies
CASES = [
 ("hello", "こんにちは|やあ|はろお|こんちわ|おおい", "こんにちわ|あいさつして", "こんにちは。きょうもよろしくね。|こんにちは。あえてうれしいな。"),
 ("morning", "おはよう|おはよお|あさだよ|おはようございます", "おきたよ|あさのあいさつをして", "おはよう。きょうもよろしくね。|おはよう。よくねむれたかな。"),
 ("night", "おやすみ|もうねるね|ねるじかんだ|おやすみなさい", "そろそろねようかな|ねることにするね", "おやすみ。ゆっくりやすんでね。|おやすみ。またあしたね。"),
 ("bye", "さようなら|ばいばい|またね|そろそろかえるね", "またこんどはなそう|じゃあね", "またね。はなせてうれしかったよ。|ばいばい。またあおうね。"),
 ("thanks", "ありがとう|ありがとお|たすかったよ|かんしゃしてるよ", "どうもありがとう|おれいをいいたいな", "どういたしまして。|こちらこそ、ありがとう。"),
 ("tired", "つかれた|きょうはつかれた|しごとでつかれた|つかれちゃった|もうくたくただ", "へとへとになったよ|きょうもつかれたなあ", "おつかれさま。すこしやすもうね。|がんばったね。ゆっくりやすんでね。"),
 ("sad", "かなしい|きょうはかなしい|かなしくなった|おちこんでいる|さみしい", "さみしくなっちゃった|きぶんがおちこんじゃった", "そばにいるよ。むりしないでね。|かなしかったんだね。はなしをきくよ。"),
 ("happy", "うれしい|いいことがあった|きょうはたのしい|とてもうれしい|たのしかった", "うれしくなっちゃった|きょうはいいひだったよ", "よかったね。わたしもうれしいよ。|すてきだね。よかったね。"),
 ("sleepy", "ねむい|とてもねむい|ねむくなった|ねむたい|ねぶそくだよ", "ねむくなってきたよ|まぶたがおもいな", "ねむいんだね。すこしやすもう。|むりしないで、やすんでね。"),
 ("hungry", "おなかがすいた|おなかすいた|はらぺこだ|おなかがぺこぺこ|ごはんたべたい", "なにかたべたくなった|おなかがへったな", "おなかがすいたんだね。ごはんにしよう。|なにかたべて、ひといきつこう。"),
 ("thirsty", "のどがかわいた|みずがのみたい|のどかわいた|おみずのみたい", "のみものがほしいな|のどがからからだよ", "おみずをのんで、ひといきつこう。|のどがかわいたんだね。みずをのもう。"),
 ("angry", "いらいらする|おこっている|はらがたつ|むかつく|おこっちゃった", "いらいらしてきたな|きもちがおさまらない", "すこしおちついて、ひといきつこう。|いやなことがあったんだね。"),
 ("anxious", "ふあんだ|しんぱいだ|きんちょうする|どきどきする|こわいよ", "しんぱいになってきた|きんちょうしているんだ", "しんぱいなんだね。ゆっくりいこう。|そばにいるよ。ひといきつこう。"),
 ("bored", "ひまだ|たいくつだ|あそぼう|はなそう|おしゃべりしよう", "なにかおはなししようよ|ひまになっちゃった", "いっしょにはなそう。きょうはどうだった。|いいよ。すこしおしゃべりしよう。"),
 ("name", "なまえは|なまえをおしえて|あなたのなまえは|だれなの|きみはだれ", "なんてよべばいいかな|おなまえをきいてもいい", "わたしは、りこだよ。よろしくね。|りこってよんでね。"),
 ("identity", "なにができる|できることは|じこしょうかいして|あなたはなに", "どんなことができるの|じぶんのことをおしえて", "わたしは、りこ。みじかいおはなしをするよ。"),
 ("wellbeing", "げんきですか|げんき|ちょうしはどう|きぶんはどう|げんきなの", "きょうのちょうしはどうかな|げんきにしてる", "げんきだよ。きいてくれてありがとう。|げんきだよ。あなたはどうかな。"),
 ("encourage", "おうえんして|はげまして|がんばるよ|これからがんばる|べんきょうするよ", "おうえんしてほしいな|やるきがほしいよ", "おうえんしているよ。むりせずいこう。|すこしずつでいいよ。おうえんしてる。"),
 ("praise", "ほめて|がんばった|べんきょうした|しごとがおわった|やりとげた", "きょうはいっぱいがんばったよ|ほめてくれるかな", "よくがんばったね。おつかれさま。|すごいね。がんばったんだね。"),
 ("sorry", "ごめんね|ごめんなさい|しつれいしました|あやまりたい", "ごめんねといいたい|すまなかったね", "だいじょうぶだよ。はなしてくれてありがとう。"),
 ("hot", "あつい|きょうはあつい|あつくなったね|あつすぎる", "あつくなってきたな|きょうもあついね", "あついね。みずをのんで、すこしやすもう。"),
 ("cold", "さむい|きょうはさむい|さむくなったね|ひえるね", "さむくなってきたよ|きょうもさむいなあ", "さむいね。あたたかくしてね。"),
 ("rain", "あめがふっている|あめだよ|きょうはあめ|あめがふってきた", "そとはあめだね|あめになっちゃった", "あめなんだね。おでかけなら、かさをわすれずにね。"),
 ("sun", "はれている|きょうははれ|いいてんきだね|そとがはれてる", "きょうもいいてんき|そとはいいてんきだよ", "いいてんきなんだね。きもちがいいね。"),
 ("like", "すきなものは|なにがすき|すきないろは|すきなことは", "どんなものがすきなの|このみをおしえて", "おはなしすることがすきだよ。"),
 ("unknown", "あしたのてんきは|いまなんじ|にほんのしゅとは|けいさんして|さいしんのにゅうすは|えいごにして|でんわして|びょうきをなおして|いちたすいちは|よていをおしえて|うたって|おかねをふやしたい", "らいしゅうははれるかな|きょうのかぶかは|くすりをえらんで|ふらんすのしゅとは", "ごめんね。それはまだわからないよ。"),
]

CHARS = ''.join(chr(i) for i in range(0x3041, 0x3097)) + 'ー。、！？0123456789'
VOCAB = ['<pad>', '<bos>', '<sep>', '<eos>', '<unk>'] + list(CHARS)
VOCAB += [f'<unused{i}>' for i in range(128-len(VOCAB))]
IDS = {c:i for i,c in enumerate(VOCAB)}

def normalize(text):
    text = unicodedata.normalize('NFKC', text).translate(str.maketrans({'!':'！','?':'？'}))
    return ''.join(chr(ord(c)-0x60) if 0x30a1 <= ord(c) <= 0x30f6 else c
                   for c in text if not c.isspace())

def encode(text):
    return [IDS.get(c, 4) for c in normalize(text)]

def decode(ids):
    return ''.join(VOCAB[i] for i in ids if 5 <= i < 5+len(CHARS))

def corpus():
    train=[]; valid=[]
    for intent, questions, held, replies in CASES:
        answers=replies.split('|')
        for q in questions.split('|'):
            for prefix in ('', 'ねえ、', 'あのね、'):
                for suffix in ('', '。'):
                    for a in answers:
                        train.append(dict(intent=intent, question=prefix+q+suffix, answer=a))
        for q in held.split('|'):
            valid.append(dict(intent=intent, question=q, answers=answers))
    assert not {e['question'] for e in train} & {e['question'] for e in valid}
    assert all(4 not in encode(e['question']+e['answer']) for e in train)
    return train, valid
