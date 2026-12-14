local GLYPHS = { quiet = "leaf", balanced = "scale", performance = "rocket" }

local function field(block, key)
	return string.match("\n" .. block, "\n" .. key .. "=([^\n]*)")
end

local function show(block)
	if type(block) ~= "string" then
		barWidget.setGlyph("gauge")
		barWidget.setTooltip("g14d: waiting for g14d-shell")
		return
	end
	local profile = field(block, "profile") or ""
	barWidget.setGlyph(GLYPHS[profile] or "gauge")
	local tip = "Profile: " .. profile
	local speaker = field(block, "speaker")
	if speaker then
		tip = tip .. "\nSpeakers: " .. speaker
	end
	barWidget.setTooltip(tip)
end

show(noctalia.state.get("block"))
noctalia.state.watch("block", show)

function onClick()
	noctalia.togglePanel("thanhnn/g14d:panel")
end
