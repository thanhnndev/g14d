-- Quick settings panel. State comes from the service (`g14d-shell watch`); a change shows at once (optimistic)
-- and goes through `g14d-shell set …`; the watch then brings the real state back.
local shell = noctalia.getConfig("shell_path") or "g14d-shell"
local gui = noctalia.getConfig("gui_path") or "g14d-gui"

local G14D_SINK = "g14d.speaker.input"

-- Options for `choices`: a label, the value sent to g14d-shell, an optional glyph.
local PROFILES = {
	{ label = "Quiet", value = "quiet", glyph = "leaf" },
	{ label = "Balanced", value = "balanced", glyph = "scale" },
	{ label = "Performance", value = "performance", glyph = "rocket" },
}
local KEYBOARD = {
	{ label = "Off", value = "0" },
	{ label = "Low", value = "1" },
	{ label = "Med", value = "2" },
	{ label = "High", value = "3" },
}

local state = nil
local lastError = nil
-- While a slider is held, incoming state must not move it under the finger.
local dragging = nil

-- Parsing -------------------------------------------------------------------------------------------------

local function parse(block)
	if type(block) ~= "string" then
		return nil
	end
	local s = { presets = {}, outputs = {}, inputs = {} }
	for line in string.gmatch(block, "[^\n]+") do
		local key, value = string.match(line, "^([%w_]+)=(.*)$")
		if key == "preset" then
			local id, profile, name = string.match(value, "^([^|]*)|([^|]*)|(.*)$")
			table.insert(s.presets, { id = id, profile = profile, name = name })
		elseif key == "output" or key == "input" then
			local name, label, volume, mute = string.match(value, "^([^|]*)|([^|]*)|([^|]*)|(.*)$")
			table.insert(s[key .. "s"], {
				name = name,
				label = label,
				volume = tonumber(volume) or 0,
				mute = mute == "true",
			})
		elseif key then
			s[key] = value
		end
	end
	return s
end

local function find(list, pred)
	for i, v in ipairs(list) do
		if pred(v) then
			return v, i
		end
	end
	return nil, nil
end

-- 0-based index of the option with this value, for ui.segmented.
local function selectedOf(options, value)
	local _, i = find(options, function(o)
		return o.value == value
	end)
	return i and (i - 1) or -1
end

local function defaultDevice(s, kind)
	local current = s["default_" .. kind]
	return (find(s[kind .. "s"], function(d)
		return d.name == current
	end))
end

-- Actions -------------------------------------------------------------------------------------------------

local function run(argv)
	local cmd = { shell, "set" }
	for _, a in ipairs(argv) do
		table.insert(cmd, a)
	end
	noctalia.runAsync(cmd, function(result)
		if result.exitCode ~= 0 then
			lastError = (result.stderr ~= "" and result.stderr) or ("exit " .. tostring(result.exitCode))
		else
			lastError = nil
		end
		render()
	end)
end

-- Change the shown state now, then ask for it.
local function act(change, argv)
	if state then
		change(state)
	end
	render()
	run(argv)
end

-- Building blocks -----------------------------------------------------------------------------------------

local function muted(text)
	return ui.label({ text = text, fontSize = 12, color = "on_surface_variant" })
end

local function card(glyph, title, right, children)
	local head = ui.row({ gap = 8, align = "center" }, {
		ui.glyph({ name = glyph, size = 16, color = "primary" }),
		ui.label({ text = title, fontSize = 13, fontWeight = "medium" }),
		ui.spacer({}),
		right or ui.spacer({}),
	})
	local body = { head }
	for _, c in ipairs(children) do
		table.insert(body, c)
	end
	return ui.column({ fill = "surface_container", radius = 14, padding = 12, gap = 10 }, body)
end

-- Device picker, volume slider with a mute button.
local function deviceControls(s, kind)
	local list = s[kind .. "s"]
	local current = defaultDevice(s, kind)
	local labels, index = {}, 0
	for i, d in ipairs(list) do
		table.insert(labels, d.label)
		if current and d.name == current.name then
			index = i - 1
		end
	end
	local out = {}
	if #list > 1 then
		table.insert(out, ui.select({
			options = labels,
			selectedIndex = index,
			onChange = function(i, _text)
				local d = list[tonumber(i) + 1]
				if d then
					act(function(st)
						st["default_" .. kind] = d.name
					end, { kind, d.name })
				end
			end,
		}))
	elseif current then
		table.insert(out, ui.label({ text = current.label, fontSize = 13 }))
	end
	if current then
		local isOut = kind == "output"
		local volume = (dragging and dragging.kind == kind) and dragging.value or current.volume
		local glyph
		if isOut then
			glyph = current.mute and "volume-off" or "volume"
		else
			glyph = current.mute and "microphone-off" or "microphone"
		end
		table.insert(out, ui.row({ gap = 8, align = "center" }, {
			ui.button({
				glyph = glyph,
				variant = current.mute and "primary" or "ghost",
				controlSize = "sm",
				tooltip = current.mute and "Unmute" or "Mute",
				onClick = function()
					act(function()
						current.mute = not current.mute
					end, { isOut and "mute" or "mic-mute", current.mute and "off" or "on" })
				end,
			}),
			ui.slider({
				min = 0,
				max = 100,
				step = 1,
				value = math.min(volume, 100),
				flexGrow = 1,
				onChange = function(v)
					dragging = { kind = kind, value = tonumber(v) or volume }
					render()
				end,
				onDragEnd = function(v)
					local value = tonumber(v) or (dragging and dragging.value) or volume
					dragging = nil
					act(function()
						current.volume = value
					end, { isOut and "volume" or "mic-volume", tostring(value) })
				end,
			}),
			ui.label({ text = string.format("%d %%", volume), fontSize = 12, color = "on_surface_variant", minWidth = 40, textAlign = "end" }),
		}))
	end
	return out
end

-- Segmented control made of buttons, so it fills the card (ui.segmented keeps its natural width).
local function choices(options, selected, onPick)
	local buttons = {}
	for _, o in ipairs(options) do
		local on = o.value == selected
		table.insert(buttons, ui.button({
			text = o.label,
			glyph = o.glyph,
			variant = on and "primary" or "ghost",
			controlSize = "md",
			-- Room in proportion to the text, so "Performance" is not cut while "Quiet" stays small.
			flexGrow = #o.label + 6 + (o.glyph and 3 or 0),
			onClick = function()
				if not on then
					onPick(o.value)
				end
			end,
		}))
	end
	return ui.row({ gap = 2, padding = 3, radius = 12, fill = "surface_container_high" }, buttons)
end

-- Sections ------------------------------------------------------------------------------------------------

local function header(s)
	local battery = ""
	local glyph = "plug"
	if s and s.battery and s.battery ~= "" then
		battery = s.battery .. " %"
		glyph = s.on_battery == "true" and "battery-2" or "battery-charging"
	end
	return ui.row({ gap = 8, align = "center", paddingH = 4 }, {
		ui.glyph({ name = "device-laptop", size = 18, color = "primary" }),
		ui.label({ text = "Zephyrus G14", fontSize = 15, fontWeight = "semibold" }),
		ui.spacer({}),
		ui.glyph({ name = glyph, size = 14, color = "on_surface_variant" }),
		muted(battery),
		ui.button({
			glyph = "settings",
			variant = "ghost",
			controlSize = "sm",
			tooltip = "All settings",
			onClick = function()
				noctalia.runAsync({ gui })
				panel.close()
			end,
		}),
	})
end

local function performance(s)
	local other = s.on_battery == "true" and s.profile_ac or s.profile_battery
	local note = (s.on_battery == "true" and "On battery" or "Plugged in")
	if other and other ~= "" and other ~= s.profile then
		local name = string.upper(string.sub(other, 1, 1)) .. string.sub(other, 2)
		note = note .. " · " .. name .. (s.on_battery == "true" and " plugged in" or " on battery")
	end
	return card("gauge", "Performance", muted(note), {
		choices(PROFILES, s.profile, function(value)
				act(function(st)
					st.profile = value
				end, { "profile", value })
			end),
	})
end

-- Sound modes of the g14d speaker processing: a profile picker, then its options (IEQ, Custom toggles).
local function soundModes(s)
	if s.speaker == nil then
		return { muted("Sound modes: the g14d daemon isn't running.") }
	end
	local profiles, current = {}, nil
	for _, p in ipairs(s.presets) do
		if not find(profiles, function(x)
			return x == p.profile
		end) then
			table.insert(profiles, p.profile)
		end
		if p.id == s.speaker then
			current = p
		end
	end
	local _, pIndex = find(profiles, function(x)
		return current and x == current.profile
	end)
	local out = {
		ui.row({ gap = 8, align = "center" }, {
			ui.label({ text = "Sound mode", fontSize = 13, flexGrow = 1 }),
			ui.select({
				options = profiles,
				selectedIndex = (pIndex or 1) - 1,
				onChange = function(i, _text)
					local profile = profiles[tonumber(i) + 1]
					local first = find(s.presets, function(p)
						return p.profile == profile
					end)
					if first then
						act(function(st)
							st.speaker = first.id
						end, { "speaker", first.id })
					end
				end,
			}),
		}),
	}
	if current then
		local options = {}
		for _, p in ipairs(s.presets) do
			if p.profile == current.profile then
				table.insert(options, { label = string.match(p.name, " · (.*)$") or "Default", value = p.id })
			end
		end
		if #options > 1 then
			table.insert(out, choices(options, s.speaker, function(value)
					act(function(st)
						st.speaker = value
					end, { "speaker", value })
				end))
		end
	end
	if s.speaker_running ~= "true" then
		table.insert(out, ui.label({ text = "Processing is stopped.", fontSize = 12, color = "error" }))
	end
	if s.speaker_error and s.speaker_error ~= "" then
		table.insert(out, ui.label({ text = s.speaker_error, fontSize = 12, color = "error" }))
	end
	return out
end

local function sound(s)
	local children = deviceControls(s, "output")
	if s.default_output == G14D_SINK then
		for _, c in ipairs(soundModes(s)) do
			table.insert(children, c)
		end
	else
		table.insert(children, muted("Sound modes apply to the laptop speakers."))
	end
	return card("volume", "Sound", nil, children)
end

local function microphone(s)
	local children = deviceControls(s, "input")
	local noise = s.noise or ""
	local installed = noise == "on" or noise == "off"
	table.insert(children, ui.row({ gap = 8, align = "center" }, {
		ui.column({ gap = 2, flexGrow = 1 }, {
			ui.label({ text = "Noise suppression", fontSize = 13 }),
			muted(installed and "Removes background noise for every app" or "Not installed yet"),
		}),
		ui.toggle({
			checked = noise == "on",
			enabled = installed,
			onChange = function(v)
				local on = v == "true"
				act(function(st)
					st.noise = on and "on" or "off"
				end, { "noise", on and "on" or "off" })
			end,
		}),
	}))
	return card("microphone", "Microphone", nil, children)
end

local function tile(glyph, title, value, detail)
	return ui.column({ fill = "surface_container", radius = 14, padding = 12, gap = 4, flexGrow = 1 }, {
		ui.row({ gap = 6, align = "center" }, {
			ui.glyph({ name = glyph, size = 14, color = "primary" }),
			muted(title),
		}),
		ui.label({ text = value, fontSize = 16, fontWeight = "semibold" }),
		detail,
	})
end

local function tiles(s)
	local gpu = s.gpu_mux == "discrete" and "Discrete" or "Hybrid"
	return ui.row({ gap = 10 }, {
		tile("cpu", "GPU", gpu, muted(s.dgpu == "off" and "RTX off" or "RTX on")),
		tile(
			"battery-charging",
			"Charge limit",
			(s.charge_limit or "?") .. " %",
			ui.button({
				text = "Full charge once",
				variant = "ghost",
				controlSize = "sm",
				fontSize = 12,
				contentAlign = "start",
				tooltip = "Charge to 100 % this time, then back to the limit",
				onClick = function()
					run({ "charge-once" })
				end,
			})
		),
	})
end

local function keyboard(s)
	if s.keyboard == nil then
		return nil
	end
	return card("keyboard", "Keyboard light", nil, {
		choices(KEYBOARD, s.keyboard, function(value)
				act(function(st)
					st.keyboard = value
				end, { "keyboard", value })
			end),
	})
end

function render()
	local s = state
	local children = { header(s) }
	if s == nil then
		table.insert(children, card("hourglass", "Starting", nil, { muted("Waiting for g14d-shell…") }))
	elseif s.asusd_error then
		table.insert(children, card("alert-triangle", "asusd", nil, { muted(s.asusd_error) }))
	else
		table.insert(children, performance(s))
		table.insert(children, sound(s))
		table.insert(children, microphone(s))
		table.insert(children, tiles(s))
		local kb = keyboard(s)
		if kb then
			table.insert(children, kb)
		end
	end
	if lastError then
		table.insert(children, ui.label({ text = lastError, fontSize = 12, color = "error" }))
	end
	panel.render(ui.column({ padding = 6, gap = 10, align = "stretch" }, children))
end

noctalia.state.watch("block", function(block)
	if dragging then
		return
	end
	state = parse(block)
	render()
end)

function onOpen(_context)
	dragging = nil
	state = parse(noctalia.state.get("block"))
	render()
end
