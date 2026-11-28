// Run with Windows Node and a local CharaDock installation.
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");
const [source, profile, output] = process.argv.slice(2);
const { SpeechCppClient, waveDataUrl } = require(path.join(source, "desktop/lib/speech-cpp-client.cjs"));
const prefs = JSON.parse(fs.readFileSync(path.join(profile, "preferences.json"))).characterTtsProfiles["amber-avatar"];
if (prefs.irodoriVoiceId !== "builtin-kohaku" || prefs.irodoriMode !== "reference" || prefs.irodoriVersion !== "v4-mf")
  throw Error("The installed Kohaku reference or Irodori model differs from the training recipe.");
const manifest = require(path.join(source, "desktop/lib/speech-cpp-manifest.json"));
const installation = path.join(profile, "tts-models", manifest.directoryName);
const reference = path.join(profile, "irodori-voices", "builtin-kohaku.wav");
const referenceHash = crypto.createHash("sha256").update(fs.readFileSync(reference)).digest("hex");
if (referenceHash !== "ab9c4a4d634d05fd37dd4d830a1703e0257b0e4fad8259f922b154e2350dd871") throw Error("Unexpected reference.");
const client = new SpeechCppClient();
const options = {
  executablePath: path.join(installation, "runtime", "speech.exe"),
  modelPath: path.join(installation, "models", "Irodori-TTS-866M-MF-v4.1-F16.gguf"),
  referenceAudioPath: reference, mode: "reference", playbackRate: 1, steps: 6
};
async function run() {
  fs.mkdirSync(output, {recursive:true});
  const rows = fs.readFileSync(path.join(__dirname, "phrases.tsv"), "utf8").trim().split(/\r?\n/).slice(1);
  for (const [index, row] of rows.entries()) {
    const [split, text] = row.split("\t");
    const file = path.join(output, index + ".wav");
    if (fs.existsSync(file)) continue;
    const first = await client.start({...options, seed: 4300 + index, ownerId:1, chunks:[{text, instructions:prefs.irodoriCaption}]});
    const pcm = [];
    let response = first;
    while (true) {
      if (response.pcmChunk) pcm.push(Buffer.from(response.pcmChunk,"base64"));
      if (response.done) break;
      response = await client.next(first.streamId,1);
    }
    const samples = Buffer.concat(pcm);
    if (samples.length < 24000) throw Error("Short output for " + text);
    fs.writeFileSync(file + ".part", Buffer.from(waveDataUrl(samples.toString("base64"),client.sampleRate).split(",")[1],"base64"));
    fs.renameSync(file + ".part", file);
    console.log(index,split, samples.length / (2 * client.sampleRate));
  }
}
run().catch(e=>{console.error(e);process.exitCode=1;}).finally(()=>client.stop());
