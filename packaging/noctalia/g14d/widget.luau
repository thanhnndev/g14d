-- ROG red (ui.rs ACCENT) for the glyph, grey while there is no state yet.
local ACCENT, FAINT = "#e0383e", "#60636c"
local GLYPHS = { quiet = "leaf", balanced = "scale", performance = "rocket" }

local function field(block, key)
	return string.match("\n" .. block, "\n" .. key .. "=([^\n]*)")
end

local function show(block)
	if type(block) ~= "string" then
		barWidget.setGlyph("gauge")
		barWidget.setColor(FAINT)
		barWidget.setTooltip("g14d: waiting for g14d-shell")
		return
	end
	local profile = field(block, "profile") or ""
	barWidget.setGlyph(GLYPHS[profile] or "gauge")
	barWidget.setColor(ACCENT)
	local rows = { { "PROFILE", string.upper(profile) } }
	local speaker = field(block, "speaker")
	if speaker then
		table.insert(rows, { "SPEAKERS", speaker })
	end
	barWidget.setTooltip(rows)
end

show(noctalia.state.get("block"))
noctalia.state.watch("block", show)

function onClick()
	noctalia.togglePanel("thanhnn/g14d:panel")
end
