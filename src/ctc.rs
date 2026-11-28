//! Greedy CTC dekódování – port `_greedy_ctc` z `tuzkaocr/ocr/recognizer.py`.

/// Jedno slovo na řádku. Časové indexy jsou v krocích výstupu modelu
/// (backbone má stride 2, tj. krok `t` odpovídá sloupcům `2t..2t+2` výřezu).
#[derive(Debug, Clone, PartialEq)]
pub struct WordSpan {
    pub text: String,
    pub t_start: usize,
    pub t_end: usize,
    /// Časový krok každého znaku slova.
    pub char_ts: Vec<usize>,
    /// Confidence (maximum softmaxu) každého znaku slova.
    pub char_conf: Vec<f32>,
}

/// Výsledek rozpoznání jednoho řádku.
#[derive(Debug, Clone, PartialEq)]
pub struct LineResult {
    pub text: String,
    pub words: Vec<WordSpan>,
    /// Průměrná confidence emitovaných znaků (0, když řádek nic neobsahuje).
    pub confidence: f64,
}

/// Index maxima (první při shodě, jako `numpy.argmax`) a maximum softmaxu jednoho
/// časového kroku.
pub fn argmax_and_pmax(row: &[f32]) -> (usize, f32) {
    let mut best = 0;
    let mut max = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > max {
            max = v;
            best = i;
        }
    }
    // softmax(max) = exp(0) / Σ exp(l - max) = 1 / Σ exp(l - max)
    let sum: f64 = row.iter().map(|&v| f64::from((v - max).exp())).sum();
    (best, (1.0 / sum) as f32)
}

/// Dekóduje logity tvaru `[time, classes]` (řádkově uložené) na text a slova.
/// `chars` jsou znaky bez blanku; třída `c > 0` odpovídá `chars[c - 1]`.
pub fn greedy_ctc(logits: &[f32], classes: usize, chars: &[String]) -> LineResult {
    assert!(
        classes > 0 && logits.len().is_multiple_of(classes),
        "logity nemají tvar [time, classes]"
    );

    struct Event<'a> {
        ch: &'a str,
        t: usize,
        p: f32,
    }

    let mut events = Vec::new();
    let mut prev = 0;
    for (t, row) in logits.chunks_exact(classes).enumerate() {
        let (idx, p) = argmax_and_pmax(row);
        if idx != 0 && idx != prev {
            events.push(Event {
                ch: chars[idx - 1].as_str(),
                t,
                p,
            });
        }
        prev = idx;
    }

    let text: String = events.iter().map(|e| e.ch).collect();
    let confidence = if events.is_empty() {
        0.0
    } else {
        events.iter().map(|e| f64::from(e.p)).sum::<f64>() / events.len() as f64
    };

    let mut words = Vec::new();
    let mut current: Option<WordSpan> = None;
    for e in &events {
        if e.ch == " " {
            if let Some(mut word) = current.take() {
                word.t_end = e.t - 1;
                words.push(word);
            }
        } else {
            let word = current.get_or_insert_with(|| WordSpan {
                text: String::new(),
                t_start: e.t,
                t_end: e.t,
                char_ts: Vec::new(),
                char_conf: Vec::new(),
            });
            word.text.push_str(e.ch);
            word.char_ts.push(e.t);
            word.char_conf.push(e.p);
        }
    }
    if let Some(mut word) = current {
        word.t_end = *word.char_ts.last().expect("slovo má aspoň jeden znak");
        words.push(word);
    }

    LineResult {
        text,
        words,
        confidence,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars() -> Vec<String> {
        [" ", "a", "b"].iter().map(|s| s.to_string()).collect()
    }

    /// Logity, kde v každém kroku vyhrává zadaná třída.
    fn one_hot(seq: &[usize], classes: usize) -> Vec<f32> {
        seq.iter()
            .flat_map(|&c| (0..classes).map(move |i| if i == c { 10.0 } else { 0.0 }))
            .collect()
    }

    #[test]
    fn collapses_repeats_and_splits_words() {
        // blank, a, a, blank, a, mezera, b, b, blank
        let logits = one_hot(&[0, 2, 2, 0, 2, 1, 3, 3, 0], 4);
        let r = greedy_ctc(&logits, 4, &chars());
        assert_eq!(r.text, "aa b");
        assert_eq!(r.words.len(), 2);
        assert_eq!(r.words[0].text, "aa");
        assert_eq!((r.words[0].t_start, r.words[0].t_end), (1, 4));
        assert_eq!(r.words[0].char_ts, vec![1, 4]);
        assert_eq!(r.words[1].text, "b");
        assert_eq!((r.words[1].t_start, r.words[1].t_end), (6, 6));
    }

    #[test]
    fn empty_line() {
        let logits = one_hot(&[0, 0, 0], 4);
        let r = greedy_ctc(&logits, 4, &chars());
        assert_eq!(r.text, "");
        assert!(r.words.is_empty());
        assert_eq!(r.confidence, 0.0);
    }

    #[test]
    fn argmax_takes_first_on_tie() {
        assert_eq!(argmax_and_pmax(&[1.0, 3.0, 3.0]).0, 1);
    }
}
