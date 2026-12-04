//! HF chat templates.

use std::path::Path;

use quench_serde::{Map, Value};
use quench_template::{Environment, Error as TemplateError, ErrorKind};

use crate::json::python_dumps;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "chat template: {}", self.0)
    }
}

impl std::error::Error for Error {}

/// A model's chat template, ready to render.
pub struct ChatTemplate {
    env: Environment,
    bos_token: String,
    eos_token: String,
}

impl std::fmt::Debug for ChatTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatTemplate")
            .field("eos_token", &self.eos_token)
            .finish_non_exhaustive()
    }
}

/// A special token in `tokenizer_config.json`: a string or `{"content": ...}`.
fn token_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Object(m)) => m
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        _ => String::new(),
    }
}

impl ChatTemplate {
    /// Reads the template from `chat_template.jinja` or `tokenizer_config.json` in a model
    /// directory. `Ok(None)` when the model has none (base models).
    pub fn from_model_dir(dir: &Path) -> Result<Option<Self>, Error> {
        let config: Value = std::fs::read_to_string(dir.join("tokenizer_config.json"))
            .ok()
            .and_then(|t| quench_serde::json::parse(&t).ok())
            .unwrap_or(Value::Null);
        let source = match std::fs::read_to_string(dir.join("chat_template.jinja")) {
            Ok(s) => Some(s),
            Err(_) => match config.get("chat_template") {
                Some(Value::String(s)) => Some(s.clone()),
                // A list of named templates: take "default".
                Some(Value::Array(list)) => list
                    .iter()
                    .find(|t| t.get("name").and_then(Value::as_str) == Some("default"))
                    .and_then(|t| t.get("template").and_then(Value::as_str))
                    .map(String::from),
                _ => None,
            },
        };
        let Some(source) = source else {
            return Ok(None);
        };
        Self::new(
            &source,
            &token_text(config.get("bos_token")),
            &token_text(config.get("eos_token")),
        )
        .map(Some)
    }

    pub fn new(source: &str, bos_token: &str, eos_token: &str) -> Result<Self, Error> {
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.add_filter("tojson", |v, args| {
            let indent = args.get(0, "indent");
            Ok(Value::String(python_dumps(
                v,
                indent.and_then(Value::as_u64).map(|n| n as usize),
            )))
        });
        env.add_function("raise_exception", |args| {
            let msg = args
                .positional
                .first()
                .and_then(Value::as_str)
                .unwrap_or("raise_exception")
                .to_string();
            Err(TemplateError::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |args| {
            // Templates use it for "today's date" (Llama 3 asks for `%d %b %Y`). UTC.
            let format = args
                .positional
                .first()
                .and_then(Value::as_str)
                .unwrap_or("%d %b %Y");
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            Ok(Value::String(strftime(format, now)))
        });
        env.add_template("chat", source)
            .map_err(|e| Error(e.to_string()))?;
        Ok(Self {
            env,
            bos_token: bos_token.into(),
            eos_token: eos_token.into(),
        })
    }

    /// Renders `messages` (`OpenAI` shape). `extra` holds `chat_template_kwargs` such as
    /// `enable_thinking`; they become template variables.
    pub fn render(
        &self,
        messages: &Value,
        tools: Option<&Value>,
        add_generation_prompt: bool,
        extra: Option<&Map>,
    ) -> Result<String, Error> {
        let mut ctx = Map::new();
        ctx.insert("messages", normalise_messages(messages));
        if let Some(t) = tools.filter(|t| !matches!(t, Value::Null)) {
            ctx.insert("tools", t.clone());
        }
        ctx.insert("add_generation_prompt", Value::Bool(add_generation_prompt));
        ctx.insert("bos_token", Value::String(self.bos_token.clone()));
        ctx.insert("eos_token", Value::String(self.eos_token.clone()));
        if let Some(extra) = extra {
            for (k, v) in extra {
                ctx.insert(k.clone(), v.clone());
            }
        }
        self.env
            .render("chat", &Value::Object(ctx))
            .map_err(|e| Error(e.to_string()))
    }
}

/// `OpenAI` requests may send tool-call `arguments` as a JSON string; templates expect a mapping
/// (vLLM and transformers parse it the same way). Content given as a list of text parts is kept
/// as is: templates handle both forms.
fn normalise_messages(messages: &Value) -> Value {
    let Value::Array(list) = messages else {
        return messages.clone();
    };
    Value::Array(
        list.iter()
            .map(|m| {
                let mut m = m.clone();
                if let Some(Value::Array(calls)) = m.get_mut("tool_calls") {
                    for call in calls {
                        if let Some(args) = call
                            .get_mut("function")
                            .and_then(|f| f.get_mut("arguments"))
                            && let Value::String(text) = args
                            && let Ok(parsed) = quench_serde::json::parse(text)
                        {
                            *args = parsed;
                        }
                    }
                }
                m
            })
            .collect(),
    )
}

/// Python's `strftime` for a Unix time in UTC: `%Y %y %m %d %e %j %H %I %M %S %p %a %A %b %B
/// %h %F %T %D %%`; any other `%x` is written as it stands.
pub(crate) fn strftime(format: &str, unix_secs: u64) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    /// Days before each month in a common year.
    const BEFORE: [i64; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let days = (unix_secs / 86_400) as i64;
    let secs = unix_secs % 86_400;
    let (hour, minute, second) = (secs / 3600, secs / 60 % 60, secs % 60);
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let yday = BEFORE[(month - 1) as usize] + day + i64::from(leap && month > 2);
    let weekday = (days + 4).rem_euclid(7) as usize; // 1970-01-01 was a Thursday
    let month_name = MONTHS[(month - 1) as usize];
    let hour12 = if hour % 12 == 0 { 12 } else { hour % 12 };
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let Some(f) = chars.next() else {
            out.push('%');
            break;
        };
        let piece = match f {
            'Y' => year.to_string(),
            'y' => format!("{:02}", year.rem_euclid(100)),
            'm' => format!("{month:02}"),
            'd' => format!("{day:02}"),
            'e' => format!("{day:>2}"),
            'j' => format!("{yday:03}"),
            'H' => format!("{hour:02}"),
            'I' => format!("{hour12:02}"),
            'M' => format!("{minute:02}"),
            'S' => format!("{second:02}"),
            'p' => (if hour < 12 { "AM" } else { "PM" }).to_string(),
            'a' => DAYS[weekday][..3].to_string(),
            'A' => DAYS[weekday].to_string(),
            'b' | 'h' => month_name[..3].to_string(),
            'B' => month_name.to_string(),
            'F' => format!("{year}-{month:02}-{day:02}"),
            'T' => format!("{hour:02}:{minute:02}:{second:02}"),
            'D' => format!("{month:02}/{day:02}/{:02}", year.rem_euclid(100)),
            '%' => "%".to_string(),
            other => format!("%{other}"),
        };
        out.push_str(&piece);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::strftime;

    #[test]
    fn strftime_matches_python() {
        // python3 -c 'import time; print(time.strftime(F, time.gmtime(T)))'
        let t = 1_796_390_228; // 2026-12-04 13:17:08 UTC, a Friday
        assert_eq!(strftime("%d %b %Y", t), "04 Dec 2026");
        assert_eq!(
            strftime("%A %B %e, %Y %I:%M %p", t),
            "Friday December  4, 2026 01:17 PM"
        );
        assert_eq!(
            strftime("%F %T %j %y %D %a %h %%", t),
            "2026-12-04 13:17:08 338 26 12/04/26 Fri Dec %"
        );
        assert_eq!(strftime("%Y-%m-%d %H %q", 951_782_400), "2000-02-29 00 %q"); // leap day
        assert_eq!(strftime("%j", 978_220_800), "366"); // 2000-12-31
        assert_eq!(strftime("%a %F", 0), "Thu 1970-01-01");
    }
}
