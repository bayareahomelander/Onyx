//! The string formats of JSON Schema that the engine enforces.

use std::sync::{LazyLock, OnceLock};

use regex::Regex;

use crate::regex_engine::{compile_pattern_dfa, restrict, schema_pattern_search, CompiledDfa};

/// A value of the `format` keyword.
///
/// Generation keeps to the part of a format that also parses as the type
/// Pydantic declares with it, such as `datetime` or `EmailStr`. Values that a
/// schema lists itself only have to follow the standard.
pub struct Format {
    pub name: &'static str,
    /// The most characters allowed, where the patterns do not limit them.
    pub max_length: Option<usize>,
    /// What the standard allows, as far as a regex can tell.
    standard: String,
    /// What is never generated of that: all with a match for one of these.
    omitted: &'static [&'static str],
    matcher: OnceLock<Regex>,
    generated: OnceLock<CompiledDfa>,
}

// Digits are spelled out below, as `\d` would match those of any script.

const DATE: &str = concat!(
    "(?:[0-9]{4}-(?:0[13578]|1[02])-(?:0[1-9]|[12][0-9]|3[01])",
    "|[0-9]{4}-(?:0[469]|11)-(?:0[1-9]|[12][0-9]|30)",
    "|[0-9]{4}-02-(?:0[1-9]|1[0-9]|2[0-8])",
    "|(?:[0-9]{2}(?:0[48]|[2468][048]|[13579][26])|(?:[02468][048]|[13579][26])00)-02-29)",
);
/// RFC 3339 `full-time`, which always ends in an offset.
const TIME: &str = concat!(
    r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?",
    "(?:[Zz]|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
);
/// RFC 3339 appendix A. No unit between two others can be left out.
const DURATION: &str = concat!(
    "P(?:[0-9]+W",
    "|(?:[0-9]+Y(?:[0-9]+M(?:[0-9]+D)?)?|[0-9]+M(?:[0-9]+D)?|[0-9]+D)",
    "(?:T(?:[0-9]+H(?:[0-9]+M(?:[0-9]+S)?)?|[0-9]+M(?:[0-9]+S)?|[0-9]+S))?",
    "|T(?:[0-9]+H(?:[0-9]+M(?:[0-9]+S)?)?|[0-9]+M(?:[0-9]+S)?|[0-9]+S))",
);
const HOSTNAME: &str = concat!(
    "[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?",
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*",
);
const IPV4: &str = concat!(
    r"(?:(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])\.){3}",
    "(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])",
);
const UUID: &str = "[0-9A-Fa-f]{8}-(?:[0-9A-Fa-f]{4}-){3}[0-9A-Fa-f]{12}";

/// RFC 5321 `Mailbox`: a plain or quoted name at a domain or address literal.
fn email() -> String {
    let atom = "[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+";
    let quoted = r#""(?:[ !#-\[\]-~]|\\[ -~])*""#;
    format!(r"(?:{atom}(?:\.{atom})*|{quoted})@(?:{HOSTNAME}|\[[!-Z^-~]+\])")
}

/// RFC 3986 `IPv6address`: eight groups, or fewer around one `::`. The last two
/// can be written as an IPv4 address.
fn ipv6() -> String {
    let group = "[0-9A-Fa-f]{1,4}";
    let last_two = format!("(?:{group}:{group}|{IPV4})");
    let up_to = |groups: usize| match groups {
        0 => String::new(),
        _ => format!("(?:(?:{group}:){{0,{}}}{group})?", groups - 1),
    };
    let mut forms = vec![format!("(?:{group}:){{6}}{last_two}")];
    for after in 0..=5 {
        forms.push(format!("{}::(?:{group}:){{{after}}}{last_two}", up_to(5 - after)));
    }
    forms.push(format!("{}::{group}", up_to(6)));
    forms.push(format!("{}::", up_to(7)));
    forms.join("|")
}

/// Python's dates start at year 1.
const YEAR_0: &str = "^0000";
/// Python's times have no leap seconds.
const LEAP_SECOND: &str = ":60";
/// Python reads no lower-case `z`, and RFC 3339 recommends upper case for both.
const LOWER_CASE: &str = "[tz]";
/// Finer than nanoseconds, so that a fraction ends. Python keeps microseconds.
const LONG_FRACTION: &str = r"\.[0-9]{10}";

static FORMATS: LazyLock<[Format; 9]> = LazyLock::new(|| {
    let format = |name, standard, omitted, max_length| Format {
        name,
        max_length,
        standard,
        omitted,
        matcher: OnceLock::new(),
        generated: OnceLock::new(),
    };
    [
        format("date", DATE.into(), &[YEAR_0], None),
        format("time", TIME.into(), &[LEAP_SECOND, LOWER_CASE, LONG_FRACTION], None),
        format(
            "date-time",
            format!("{DATE}[Tt]{TIME}"),
            &[YEAR_0, LEAP_SECOND, LOWER_CASE, LONG_FRACTION],
            None,
        ),
        // Pydantic reads at most 999,999,999 days, and less than 2^32 seconds
        // in hours, minutes and seconds. Numbers this short never add up to more.
        format("duration", DURATION.into(), &["[0-9]{7}[YMWDH]", "[0-9]{9}S"], None),
        format(
            "email",
            email(),
            &[
                // RFC 5321 limits the name to 64 characters.
                "^[^@]{65}",
                // Pydantic's `EmailStr` refuses quoted names, address literals,
                // and domains that cannot be on the public internet.
                r#"["\[]"#,
                "@[^.]*$",
                "[0-9]$",
                r"@.*\.(?i:arpa|invalid|local|localhost|onion|test)$",
                // As for `hostname`.
                r"@(?:.*\.)?[^.]{2}--",
            ],
            Some(254),
        ),
        // Labels like `xn--...` hold Punycode, which a regex cannot check. No
        // others may have these two hyphens.
        format("hostname", HOSTNAME.into(), &[r"(?:^|\.)[^.]{2}--"], Some(253)),
        format("ipv4", IPV4.into(), &[], None),
        format("ipv6", ipv6(), &[], None),
        format("uuid", UUID.into(), &[], None),
    ]
});

impl Format {
    /// The format with this name, or an error that lists the supported ones.
    pub fn named(name: &str) -> Result<&'static Self, String> {
        FORMATS.iter().find(|format| format.name == name).ok_or_else(|| {
            let supported: Vec<_> = FORMATS.iter().map(|format| format.name).collect();
            format!("unsupported format '{name}'; supported formats are {}", supported.join(", "))
        })
    }

    /// Whether the standard allows this text. What a regex cannot tell, such as
    /// which days had a leap second, is allowed.
    pub fn allows(&self, text: &str) -> bool {
        let matcher = self.matcher.get_or_init(|| {
            Regex::new(&format!("^(?:{})$", self.standard)).expect("built-in format")
        });
        self.max_length.map_or(true, |max| text.len() <= max) && matcher.is_match(text)
    }

    /// Whether the standard allows no text in both formats.
    pub fn excludes(&self, other: &Self) -> bool {
        let overlap = |left: &Self, right: &Self| {
            left.name == "hostname"
                && matches!(right.name, "date" | "duration" | "ipv4" | "uuid")
        };
        self.name != other.name && !overlap(self, other) && !overlap(other, self)
    }

    /// A DFA for the texts to generate, other than that it does not enforce
    /// `max_length`. It is built once and serves every schema.
    pub fn generated(&self) -> &CompiledDfa {
        self.generated.get_or_init(|| {
            let compile = |pattern: &str| compile_pattern_dfa(pattern).expect("built-in format");
            let standard = compile(&format!("(?:{})$", self.standard));
            if self.omitted.is_empty() {
                return standard;
            }
            let omitted = compile(&schema_pattern_search(&self.omitted.join("|")));
            restrict(&standard, &omitted, false).expect("built-in format")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraint::ConstraintEngine;
    use crate::json_engine::JsonEngine;
    use crate::regex_engine::shortest_match_bytes;
    use serde_json::{json, Value};

    /// Whether the engine can write this text as a string of the schema.
    fn generates(schema: &Value, text: &str) -> bool {
        let vocabulary = (0..=u8::MAX).map(|byte| vec![byte]).collect();
        let mut engine = JsonEngine::new(vocabulary, &schema.to_string()).unwrap();
        json!(text).to_string().bytes().all(|byte| engine.advance(byte.into()).is_ok())
            && engine.is_finished()
    }

    /// Texts of a format that are generated, that only the standard allows, and
    /// that are not of the format. Many are from the JSON Schema test suite.
    type Examples = (&'static str, &'static [&'static str], &'static [&'static str], &'static [&'static str]);

    const EXAMPLES: [Examples; 9] = [
        (
            "date",
            &["1963-06-19", "2024-02-29", "2000-02-29", "0400-02-29", "0001-01-01", "9999-12-31", "2023-04-30"],
            &["0000-01-01", "0000-02-29"],
            &[
                "2023-02-29", "1900-02-29", "0100-02-29", "2024-02-30", "2023-04-31", "2023-01-32", "2023-13-01",
                "2023-00-10", "2023-01-00", "1998-1-20", "20230328", "2023-W13-2", "12020-01-01", "06/19/1963", "",
                "2024-01-15\n", " 2024-01-15", "1963-06-1৪", "2024-01-15T00:00:00Z",
            ],
        ),
        (
            "time",
            &[
                "00:00:00Z", "23:59:59Z", "08:30:06.283185Z", "08:30:06.123456789Z", "08:30:06+00:20",
                "08:30:06-08:00", "12:34:56-00:00", "12:00:00.5+23:59",
            ],
            &["23:59:60Z", "15:59:60-08:00", "08:30:06z", "08:30:06.1234567891Z"],
            &[
                "12:00:00", "24:00:00Z", "00:60:00Z", "00:00:61Z", "01:02:03+24:00", "01:02:03+00:60", "12:00Z",
                "01:02:03Z+00:30", "08:30:06+0130", "08:30:06+01", "08:30:06.Z", "08:30:06,5Z", "8:30:06Z", "1২:00:00Z",
            ],
        ),
        (
            "date-time",
            &[
                "1963-06-19T08:30:06Z", "1963-06-19T08:30:06.283185Z", "1937-01-01T12:00:27.87+00:20",
                "1990-12-31T15:59:50.123-08:00", "2020-02-29T00:00:00Z", "0001-01-01T00:00:00+23:59",
                "9999-12-31T23:59:59.999999999-23:59",
            ],
            &["1998-12-31T23:59:60Z", "1963-06-19t08:30:06.283185z", "0000-01-01T00:00:00Z"],
            &[
                "1963-06-19T08:30:06", "1963-06-19 08:30:06Z", "2021-02-29T00:00:00Z", "1990-02-31T15:59:59.123-08:00",
                "1990-12-31T15:59:59-24:00", "1990-12-31T24:00:00Z", "1985-04-12T23:20Z", "1963-06-19",
                "2022-07-08T00:14:07Z[Europe/London]",
            ],
        ),
        (
            "duration",
            &[
                "P4DT12H30M5S", "P4Y", "PT0S", "P0D", "P1M", "PT1M", "PT36H", "P1DT12H", "P2W", "P1Y2M3DT4H5M6S",
                "P1M2D", "PT1M2S", "P01D", "P999999Y999999M999999DT999999H999999M99999999S",
            ],
            &["P1234567D", "PT1234567H", "PT123456789S"],
            &[
                "PT1D", "P", "PT", "P1DT", "P2D1Y", "P1D2H", "P2S", "P1", "P1Y2D", "PT1H2S", "P1Y2W", "P1WT1H",
                "PT0.5S", "-P1D", "P-1D", "p1d", "4DT12H", "",
            ],
        ),
        (
            "email",
            &[
                "joe.bloggs@example.com", "~te~st~@example.com", "o'brien+news/2@mail.example.co.uk", "a@b.c", "a@1.b0c",
                "test@c--n.com", "test.local@xlocal.com", "local@test.localhosts", "ab--cd@example.com",
            ],
            &[
                "\"joe bloggs\"@example.com", "joe.bloggs@[127.0.0.1]", "joe@[IPv6:::1]", "test@io", "test@localhost",
                "test@255.255.255.255", "ann@corp.local", "ann@mail.app.TEST", "ann@xn--bcher-kva.example",
                "ann@mail.ab--cd.example",
            ],
            &[
                "2962", "@example.com", "joe@", ".test@example.com", "test.@example.com", "te..st@example.com",
                "joe bloggs@example.com", "a@b@c.org", "a@é.org", "aé@iana.org", "test@.iana.org", "test@iana.org.",
                "test@iana..com", "test@-iana.org", "test@iana-.com", "Joe <joe@example.com>", "a@iana.org ",
            ],
        ),
        (
            "hostname",
            &["www.example.com", "hostname", "1host", "h0stn4m3", "host-name", "a--b.com", "10.0.0.1"],
            &["xn--9n2bp8q.xn--9t4b11yi5a", "Xn--bcher-kva.example", "www.ab--cd.example"],
            &["", ".", ".example", "example.", "-hostname", "hostname-", "host_name", "ex ample.com", "a..b", "é.com"],
        ),
        (
            "ipv4",
            &["192.168.0.1", "0.0.0.0", "255.255.255.255", "10.20.30.40"],
            &[],
            &["127.0.0.0.1", "192.168.0.256", "127.0", "192.168.0.01", "0x7f.0.0.1", "192.168.1.0/24", "1.2.3.4:80", "1২7.0.0.1"],
        ),
        (
            "ipv6",
            &[
                "::", "::1", "d6::", "1:d6::42", "::42:ff:1", "1:2:3:4:5:6:7:8", "2001:DB8::1", "1:2::3:4:5:6",
                "::1:2:3:4:5:6", "::2:3:4:5:6:7:8", "1:2:3:4:5:6:7::", "1::d6:192.168.0.1", "::ffff:192.168.0.1",
                "::1:2:3:4:5:1.2.3.4", "1000:1000:1000:1000:1000:1000:255.255.255.255",
            ],
            &[],
            &[
                "12345::", "::abcef", ":2:3:4:5:6:7:8", "1:2:3:4:5:6:7:", "1::d6::42", "1:2:3:4:5:::8", "1:2:3:4:5:6:7",
                "1:2:3:4:5:6:7:8::", "1:2:3:4::5:6:7:8", "127.0.0.1", "1::2:192.168.256.1", "::ffff:1.2.3.04", "fe80::a%eth1",
                "fe80::/64", "[::1]", "1",
            ],
        ),
        (
            "uuid",
            &[
                "2eb8aa08-aa98-11ea-b4aa-73b441d16380", "2EB8AA08-AA98-11EA-B4AA-73B441D16380",
                "00000000-0000-0000-0000-000000000000",
            ],
            &[],
            &[
                "2eb8aa08-aa98-11ea-b4aa-73b441d1638", "2eb8aa08-aa98-11ea-b4ga-73b441d16380",
                "2eb8aa08aa9811eab4aa73b441d16380", "{2eb8aa08-aa98-11ea-b4aa-73b441d16380}",
                "2eb8aa0-8aa98-11ea-b4aa-73b441d16380",
            ],
        ),
    ];

    #[test]
    fn formats_generate_part_of_what_the_standard_allows() {
        assert_eq!(EXAMPLES.map(|(name, ..)| name), FORMATS.each_ref().map(|format| format.name));
        for (name, generated, omitted, refused) in EXAMPLES {
            let format = Format::named(name).unwrap();
            let schema = json!({"type": "string", "format": name});
            for (texts, is_generated, is_allowed) in
                [(generated, true, true), (omitted, false, true), (refused, false, false)]
            {
                for text in texts {
                    assert_eq!(generates(&schema, text), is_generated, "{name} {text:?}");
                    assert_eq!(format.allows(text), is_allowed, "{name} {text:?}");
                }
            }
        }
    }

    #[test]
    fn formats_are_written_without_unicode_escapes() {
        // Every character of a generated format is one that stands for itself.
        let mut vocabulary: Vec<Vec<u8>> = (0..=u8::MAX).map(|byte| vec![byte]).collect();
        let escape = vocabulary.len();
        vocabulary.push(b"\\u".to_vec());
        for (name, generated, ..) in EXAMPLES {
            let schema = json!({"type": "string", "format": name}).to_string();
            for text in generated {
                let mut engine = JsonEngine::new(vocabulary.clone(), &schema).unwrap();
                for byte in format!("\"{text}").bytes() {
                    engine.advance(byte.into()).unwrap();
                    assert!(!engine.get_valid_tokens().contains(&escape), "{name} {text:?}");
                }
                // Finished output can hold them all the same.
                let escaped: String = text.chars().map(|c| format!("\\u{:04x}", c as u32)).collect();
                let document = format!("\"{escaped}\"");
                assert!(crate::validate_json_output(&schema, &document).is_ok(), "{name} {text:?}");
            }
        }
    }

    #[test]
    fn every_day_exists() {
        let format = Format::named("date").unwrap();
        for year in [1, 4, 100, 400, 1600, 1700, 1900, 1996, 2000, 2023, 2024, 2100, 9999] {
            let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
            for month in 0..=13 {
                let days = match month {
                    2 => 28 + i32::from(leap),
                    4 | 6 | 9 | 11 => 30,
                    1..=12 => 31,
                    _ => 0,
                };
                for day in 0..=32 {
                    let text = format!("{year:04}-{month:02}-{day:02}");
                    assert_eq!(format.allows(&text), (1..=days).contains(&day), "{text}");
                }
            }
        }
    }

    #[test]
    fn long_names_and_labels_are_limited() {
        let (hostname, email) = (json!({"type": "string", "format": "hostname"}), json!({"type": "string", "format": "email"}));
        let label = |length| "a".repeat(length);
        let labels = |lengths: &[usize]| lengths.iter().map(|&length| label(length)).collect::<Vec<_>>().join(".");
        for (schema, text, expected) in [
            (&hostname, label(63), true),
            (&hostname, label(64), false),
            (&hostname, labels(&[63, 63, 63, 61]), true),
            (&hostname, labels(&[63, 63, 63, 62]), false),
            (&email, format!("{}@b.co", label(64)), true),
            (&email, format!("{}@b.co", label(65)), false),
            (&email, format!("{}@{}", label(64), labels(&[63, 63, 61])), true),
            (&email, format!("{}@{}", label(64), labels(&[63, 63, 62])), false),
            (&email, format!("a@{}", labels(&[63, 64])), false),
        ] {
            assert_eq!(generates(schema, &text), expected, "{} {text}", text.len());
        }
    }

    #[test]
    fn formats_exclude_each_other_unless_a_text_has_both() {
        let standard = |format: &Format| compile_pattern_dfa(&format!("(?:{})$", format.standard)).unwrap();
        for left in FORMATS.iter() {
            for right in FORMATS.iter() {
                let both = restrict(&standard(left), &standard(right), true).unwrap();
                let shared = shortest_match_bytes(&both.dfa, both.initial_state);
                assert_eq!(left.excludes(right), shared.is_none(), "{} {}", left.name, right.name);
            }
        }
    }
}
