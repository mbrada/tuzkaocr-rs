//! Minimální strom XML se serializací shodnou s `xml.etree.ElementTree` (`ET.indent` a
//! `ET.tostring(..., encoding="unicode")`), aby výstup ALTO a PAGE seděl s upstreamem
//! znak po znaku.

#[derive(Clone, Debug, Default)]
pub(crate) struct Element {
    tag: String,
    attrs: Vec<(String, String)>,
    text: Option<String>,
    tail: Option<String>,
    children: Vec<Element>,
}

impl Element {
    pub fn new(tag: &str) -> Self {
        Self { tag: tag.to_string(), ..Self::default() }
    }

    /// Přidá atribut (pořadí atributů se zachovává jako v ElementTree).
    pub fn attr(&mut self, key: &str, value: impl Into<String>) -> &mut Self {
        self.attrs.push((key.to_string(), value.into()));
        self
    }

    pub fn attrs<'a>(&mut self, items: impl IntoIterator<Item = (&'a str, String)>) -> &mut Self {
        for (k, v) in items {
            self.attr(k, v);
        }
        self
    }

    /// `ET.SubElement(self, tag)`.
    pub fn sub(&mut self, tag: &str) -> &mut Element {
        self.children.push(Element::new(tag));
        self.children.last_mut().expect("právě přidaný prvek")
    }

    /// `ET.SubElement(self, tag).text = text`.
    pub fn sub_text(&mut self, tag: &str, text: impl Into<String>) -> &mut Element {
        let child = self.sub(tag);
        child.text = Some(text.into());
        child
    }

    /// `ET.indent(self, space)`.
    pub fn indent(&mut self, space: &str) {
        if !self.children.is_empty() {
            let mut indentations = vec!["\n".to_string()];
            indent_children(self, 1, space, &mut indentations);
        }
    }

    /// `ET.tostring(self, encoding="unicode")`.
    pub fn serialize(&self) -> String {
        let mut out = String::new();
        self.write(&mut out);
        out
    }

    fn write(&self, out: &mut String) {
        out.push('<');
        out.push_str(&self.tag);
        for (k, v) in &self.attrs {
            out.push(' ');
            out.push_str(k);
            out.push_str("=\"");
            escape_attrib(v, out);
            out.push('"');
        }
        let text = self.text.as_deref().filter(|t| !t.is_empty());
        if text.is_some() || !self.children.is_empty() {
            out.push('>');
            if let Some(t) = text {
                escape_cdata(t, out);
            }
            for child in &self.children {
                child.write(out);
            }
            out.push_str("</");
            out.push_str(&self.tag);
            out.push('>');
        } else {
            out.push_str(" />");
        }
        if let Some(tail) = self.tail.as_deref() {
            escape_cdata(tail, out);
        }
    }
}

fn is_blank(s: &Option<String>) -> bool {
    s.as_deref().is_none_or(|t| t.trim_matches(crate::py::is_space).is_empty())
}

fn indent_children(elem: &mut Element, level: usize, space: &str, indentations: &mut Vec<String>) {
    if indentations.len() <= level {
        let next = format!("{}{space}", indentations[level - 1]);
        indentations.push(next);
    }
    let child_indentation = indentations[level].clone();
    if is_blank(&elem.text) {
        elem.text = Some(child_indentation.clone());
    }
    for child in &mut elem.children {
        if !child.children.is_empty() {
            indent_children(child, level + 1, space, indentations);
        }
        if is_blank(&child.tail) {
            child.tail = Some(child_indentation.clone());
        }
    }
    let last = elem.children.last_mut().expect("prvek s potomky");
    if is_blank(&last.tail) {
        last.tail = Some(indentations[level - 1].clone());
    }
}

fn escape_cdata(s: &str, out: &mut String) {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(c),
        }
    }
}

fn escape_attrib(s: &str, out: &mut String) {
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\r' => out.push_str("&#13;"),
            '\n' => out.push_str("&#10;"),
            '\t' => out.push_str("&#09;"),
            _ => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_elementtree() {
        let mut r = Element::new("a");
        r.attr("x", "a&<>\"\n\r\t' ž").attr("b", "");
        r.sub_text("c", "t&<>\"'\n x");
        let d = r.sub("d");
        d.attr("q", "1");
        d.sub_text("e", "");
        d.sub_text("f", "  ");
        let g = r.sub_text("g", "keep");
        g.sub("h");
        r.indent("  ");
        assert_eq!(
            r.serialize(),
            "<a x=\"a&amp;&lt;&gt;&quot;&#10;&#13;&#09;' ž\" b=\"\">\n  <c>t&amp;&lt;&gt;\"'\n x</c>\n  \
             <d q=\"1\">\n    <e />\n    <f>  </f>\n  </d>\n  <g>keep<h />\n  </g>\n</a>"
        );
    }
}
