/* Browser-only retrieval. The only possible answer text is a line in the supplied library. */
(() => {
  'use strict';
  const stop = new Set(('a an the what whats which how many much when where who why can could should would ' +
    'my i we you your me it this that its these those their they them is are does do did have has and or ' +
    'without for about with from of on in if into out will please tell explain help show guide game give ' +
    'to by as at be also there so way some any more need take long takes best again really am exactly ' +
    'just like get find use after before up want let us go here than then ').trim().split(/\s+/));
  const aliases = {
    crafting:'craft', crafted:'craft', makes:'craft', make:'craft', build:'craft', create:'craft', recipe:'craft',
    recipes:'craft', recipebook:'craft', ingredients:'craft', materials:'craft', required:'require', requires:'require',
    get:'obtain', getting:'obtain', collect:'obtain', acquire:'obtain', gather:'obtain',
    workbench:'bench', beds:'bed', torches:'torch', planks:'plank', sticks:'stick', blocks:'block', arrows:'arrow',
    parsnips:'parsnip', grows:'grow', growing:'grow', growth:'grow', harvest:'grow', crops:'crop',
    planting:'plant', starts:'start', seeds:'seed', sprinklers:'sprinkler', tiles:'tile', days:'day', waters:'water',
    watered:'water', watering:'water', raining:'rain', rainy:'rain', forgotten:'forget', forgot:'forget', skip:'skip',
    shelter:'shelter', survival:'survive', npcs:'npc', houses:'housing', house:'housing', placement:'place',
    heals:'health', healing:'health', campfires:'campfire', opens:'open', opening:'open', hours:'open',
    unlock:'code', password:'code', codes:'code', times:'time', drops:'drop', furnaces:'furnace',
    tables:'table', pickaxes:'pickaxe', farming:'farm', nights:'night', dropped:'drop', locations:'location',
    uses:'use', used:'use', purpose:'use', craftingtable:'table', obtaining:'obtain', lights:'light'
  };
  const related = {
    craft:['require','combine','place','put'], require:['craft','combine'], obtain:['craft','drop','require'],
    grow:['water','plant'], plant:['seed','soil'], health:['regenerate'], housing:['room','npc'],
    heal:['health'], time:['open'], smelting:['smelt'], rain:['water'], survival:['night'], shelter:['night'],
    cooking:['cook'], light:['torch'], drop:['blueprint'], use:['cook','smelt','respawn']
  };
  const generic = new Set(('craft require obtain make use place first day night grow open code access time location ' +
    'use work how combine put room basic three question new all different starting right good thing start ' +
    'enough often each every take duration option name possible amount item items kind type needed help ' +
    'need step steps find information stuff way really beginner beginner selection cost price much where').split(' '));
  const anchors = new Set(('bed torch wool table bench furnace pickaxe arrows arrow housing npc campfire ' +
    'parsnip sprinkler rain water crop seed tidegate moonkeep lantern blueprint').split(' '));
  const normalize = value => value.toLowerCase().replace(/[’']/g, '').replace(/[^a-z0-9]+/g, ' ').trim();
  const tokens = value => normalize(value).split(/\s+/).filter(word => word && !stop.has(word))
    .map(word => aliases[word] || word);
  const unique = words => [...new Set(words)];

  class GuideSearch {
    constructor(guides) {
      this.guides = guides;
      this.lines = [];
      this.df = new Map();
      for (const guide of guides) {
        let heading = '';
        for (const raw of guide.text.split(/\r?\n/)) {
          const text = raw.trim();
          if (!text) continue;
          if (text.startsWith('#')) {
            heading = text.startsWith('##') ? text.replace(/^#+\s*/, '') : '';
            continue;
          }
          const words = tokens(heading + ' ' + text);
          const tf = new Map();
          for (const word of words) tf.set(word, (tf.get(word) || 0) + 1);
          for (const word of tf.keys()) this.df.set(word, (this.df.get(word) || 0) + 1);
          this.lines.push({id:this.lines.length, source:guide.source, heading, text, words, tf});
        }
      }
      this.mean = this.lines.reduce((total, line) => total + line.words.length, 0) / this.lines.length;
      this.reset();
    }
    reset() {
      this.last = null;
      this.pending = null;
    }
    recognizesGame(text,scope) {
      const input = normalize(text);
      if (/\b(minecraft|terraria|stardew|emberfall|tidegate|moonkeep)\b/.test(input)) return true;
      const terms = tokens(input);
      const hasItem = terms.some(t => anchors.has(t));
      if (hasItem && (scope || /\b(craft|crafting|recipe|respawn|npc|npcs|parsnips?|iridium)\b/.test(input))) return true;
      return !!this.last && /\b(it|its|that|them|they|those)\b/.test(input) &&
        terms.every(t => generic.has(t) || this.df.has(t) || related[t]);
    }
    rank(pool, query) {
      const n = this.lines.length;
      return pool.map(line => {
        let score = 0;
        for (const term of query) {
          const freq = line.tf.get(term) || 0;
          const df = this.df.get(term) || 0;
          const idf = Math.log(1 + (n - df + .5) / (df + .5));
          score += idf * freq * 2.5 / (freq + 1.5 * (.25 + .75 * line.words.length / this.mean));
        }
        return {line, score};
      }).filter(hit => hit.score > 0).sort((a,b) => b.score - a.score);
    }
    ask(text, scope = '') {
      const input = text.trim();
      const q = normalize(input);
      const steps = [];
      const clarify = (message, prompt) => {
        this.pending = prompt;
        return {kind:'clarify', text:message, steps:[...steps, 'Asked for a missing detail'], rounds:0, kept:0};
      };
      const refuse = rounds => ({
        kind:'refuse', text:'I couldn’t verify that in ' + (scope ? 'the ' + scope + ' guide' : 'these four guides') +
          '. Try another item or open the library to see what’s covered.',
        steps:[...steps, 'No supporting passage'], rounds, kept:0
      });
      const named = this.guides.filter(g => (' ' + q + ' ').includes(' ' + normalize(g.source) + ' ') ||
        (g.source === 'Stardew Valley' && /\bstardew\b/.test(q))).map(g => g.source);
      if (named.length > 1) return clarify('Please ask about one game at a time so I can point to the right guide.', null);
      if (scope && named.length && scope !== named[0]) {
        return clarify('You’re searching ' + scope + '. Switch the guide selector to ' + named[0] + ' or All guides.', null);
      }
      const pending = this.pending;
      this.pending = null;
      const simple = !/\b(how|what|when|who|where|why|does|can|is|which)\b/.test(q);
      let body = q.replace(/\b(minecraft|terraria|stardew(?: valley)?|emberfall)\b/g,' ').trim();
      let source = scope || named[0] || '';
      if (pending && simple && q.split(' ').length <= 4) {
        body = (pending.body + ' ' + body).trim();
        source = source || pending.source;
        steps.push('Used your clarification');
      }
      let query = unique(tokens(body));
      const follow = /\b(it|its|this|that|them|they|those)\b/.test(body);
      const use = /\b(what does it do|what (?:is|are) .+ used for|use|purpose)\b/.test(body);
      const code = query.includes('code');
      const hours = query.includes('open') || (query.includes('time') && follow);
      const gates = ['tidegate','moonkeep'];
      let gate = query.find(t => gates.includes(t));
      if (follow && !this.last && !query.some(t => anchors.has(t))) {
        return clarify('Which item or location do you mean?', {body,source});
      }
      if (this.last && (!source || source === this.last.source)) {
        if (follow && !query.some(t => anchors.has(t))) {
          query = unique([...query, ...this.last.subject]);
          gate = query.find(t => gates.includes(t));
          source = source || this.last.source;
          steps.push('Resolved a follow-up');
        } else if (!source && query.some(t => this.last.subject.includes(t))) {
          source = this.last.source;
          steps.push('Kept the previous game');
        }
      }
      if (!gate && (code || hours) && !query.some(t => !generic.has(t))) {
        return clarify('Which location do you mean? The Emberfall guide covers Tidegate and Moonkeep.', {body,source});
      }
      if (!query.length || query.every(t => generic.has(t)) && !query.includes('night')) {
        return clarify('Which item, activity or location should I look up?', {body,source});
      }
      if (!source && query.includes('torch') && !query.includes('housing') && !query.includes('npc')) {
        return clarify('Which game do you mean, Minecraft or Terraria?', {body,source});
      }
      const pool = this.lines.filter(l => !source || l.source === source);
      steps.push(source ? 'Limited to ' + source : 'Searched all four guides');
      const subjects = query.filter(t => anchors.has(t));
      const specific = query.filter(t => !generic.has(t));
      const rare = specific.filter(t => !this.df.has(t) && !related[t] &&
        !/^(?:daily|doing|able|please|per|about|tutorial|cool|easy|using|build|unlock|level|needed|thing|useful|instructions|amount|number|time|recipe|location|costs|price|people|requirements|takes|used|need)$/.test(t));
      const craft = query.includes('craft') || query.includes('require');
      const intent = /\b(cost|price|worth|sell|damage|stats|release|version|rarity|rare|buy|coordinates|durability|closing|close|closed|expires|expiry)\b/.test(body);
      const fits = (line, expanded) => {
        const has = t => line.tf.has(t);
        if (intent || rare.length) return false;
        if (subjects.some(t => !has(t) && !(expanded && related[t]?.some(has)))) return false;
        if (gate && !has(gate)) return false;
        if (code && (!gate || !has('code'))) return false;
        if (hours && !has('open')) return false;
        if (craft && !has('craft') && !(expanded && related.craft.some(has))) return false;
        if (use && !has('use') && !/\b(use|counts|helps|place)\b/i.test(line.text)) return false;
        if (query.includes('night') && !has('night')) return false;
        if (query.includes('forget') && !has('forget')) return false;
        if (query.includes('grow') && !has('grow')) return false;
        if (query.includes('blueprint') && !has('blueprint')) return false;
        if (query.some(t => ['basic','quality','iridium','wooden','stone','diamond','gold','iron'].includes(t) && !has(t))) return false;
        const hits = specific.filter(t => has(t) || (expanded && related[t]?.some(has)));
        return hits.length >= Math.max(1,Math.ceil(specific.length * .6));
      };
      let rounds = 1;
      let ranked = this.rank(pool, query);
      steps.push('BM25 ranked ' + ranked.length + ' passages');
      let matches = ranked.filter(x => fits(x.line, false));
      if (!matches.length) {
        rounds++;
        const expanded = unique([...query, ...query.flatMap(t => related[t] || [])]);
        if (expanded.length === query.length) {
          const terms = specific.filter(t => this.df.has(t));
          ranked = this.rank(pool, terms.length ? terms : query);
          steps.push('Retried with subject terms');
        } else {
          ranked = this.rank(pool, expanded);
          steps.push('Retried with related terms');
        }
        matches = ranked.filter(x => fits(x.line, true));
      }
      if (!matches.length) return refuse(rounds);
      for (const match of matches) {
        // Reward requested actions and exact phrases, then prefer the shorter quotation.
        if (craft && /\b(craft|make|require[sd]?)\b/i.test(match.line.text)) match.score += 5;
        if (query.includes('obtain') && /\b(get|collect|drops)\b/i.test(match.line.text)) match.score += 3;
        if (normalize(match.line.text).includes(body) && body.length > 3) match.score += 1;
      }
      matches.sort((a,b) => b.score - a.score || a.line.text.length - b.line.text.length);
      const line = matches[0].line;
      this.last = {source:line.source,subject:subjects.length ? subjects : specific.filter(t => line.tf.has(t))};
      steps.push('Checked the subject and quoted the source');
      return {kind:'answer', text:line.text, line, steps, rounds,kept:matches.length};
    }
  }
  globalThis.GuideSearch = GuideSearch;
})();
