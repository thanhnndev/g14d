-- Quick settings panel. State comes from the service (`g14d-shell watch`); a change shows at once (optimistic)
-- and goes through `g14d-shell set …`; the watch then brings the real state back.
local shell = noctalia.getConfig("shell_path") or "g14d-shell"
local gui = noctalia.getConfig("gui_path") or "g14d-gui"

local G14D_SINK = "g14d.speaker.input"

-- Options for `choices`: a label, the value sent to g14d-shell, an optional glyph.
local PROFILES = {
	{ label = "Quiet", value = "quiet" },
	{ label = "Balanced", value = "balanced" },
	{ label = "Performance", value = "performance" },
}
local KEYBOARD = {
	{ label = "Off", value = "0" },
	{ label = "Low", value = "1" },
	{ label = "Med", value = "2" },
	{ label = "High", value = "3" },
}

local INTERVALS = {}
for i = 0, 5 do
	table.insert(INTERVALS, { label = tostring(i), value = tostring(i) })
end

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

-- A card: icon, title, optional right-hand element, then the body. `grow` lets the last card of a column take
-- the leftover height, so both columns end on one line.
local function card(glyph, title, right, children, grow)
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
	return ui.column({ fill = "surface_container", radius = 14, padding = 12, gap = 10, flexGrow = grow and 1 or 0 }, body)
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
			ui.label({ text = string.format("%d %%", volume), fontSize = 12, color = "on_surface_variant", width = 40, textAlign = "end" }),
		}))
	end
	return out
end

-- Segmented control made of buttons, so it fills the card (ui.segmented keeps its natural width).
local function choices(options, selected, onPick, grow)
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
	return ui.row({ gap = 2, padding = 3, radius = 12, fill = "surface_container_high", flexGrow = grow and 1 or 0 }, buttons)
end

-- Sections ------------------------------------------------------------------------------------------------

local function capital(word)
	return string.upper(string.sub(word, 1, 1)) .. string.sub(word, 2)
end

-- One slim line: title left, battery right. The mini meter marks the charge limit.
local function header(s)
	local row = {
		ui.glyph({ name = "device-laptop", size = 18, color = "primary" }),
		ui.label({ text = "Zephyrus G14", fontSize = 15, fontWeight = "semibold" }),
		ui.spacer({}),
	}
	if s and s.battery and s.battery ~= "" then
		local pct, limit = tonumber(s.battery) or 0, tonumber(s.charge_limit or "") or 100
		local status, glyph
		if s.on_battery == "true" then
			status, glyph = "on battery", "battery-2"
		elseif pct >= limit - 1 then
			status, glyph = "held at " .. limit .. " %", "plug"
		else
			status, glyph = "charging to " .. limit .. " %", "battery-charging"
		end
		table.insert(row, ui.glyph({ name = glyph, size = 14, color = "on_surface_variant" }))
		table.insert(row, ui.label({ text = pct .. " %", fontSize = 13, fontWeight = "semibold" }))
		table.insert(row, ui.progress({
			progress = pct / 100,
			marker = limit < 100 and limit / 100 or nil,
			fill = (s.on_battery == "true" and pct <= 15) and "error" or "primary",
			track = "surface_container_high",
			radius = 3,
			width = 64,
			height = 6,
		}))
		table.insert(row, muted(status))
	end
	table.insert(row, ui.button({
		glyph = "settings",
		variant = "ghost",
		controlSize = "sm",
		tooltip = "All settings",
		onClick = function()
			noctalia.runAsync({ gui })
			panel.close()
		end,
	}))
	return ui.row({ gap = 8, align = "center", paddingH = 4 }, row)
end

local function performance(s)
	-- The profile applies to the power source in use; show what the other one will get.
	local onBattery = s.on_battery == "true"
	local other = onBattery and s.profile_ac or s.profile_battery
	local note = other and other ~= "" and ((onBattery and "Plugged in: " or "On battery: ") .. capital(other)) or ""
	return card("gauge", "Performance", muted(note), {
		choices(PROFILES, s.profile, function(value)
			act(function(st)
				st.profile = value
			end, { "profile", value })
		end),
	})
end

local GPU_MODES = {
	{ label = "Hybrid", value = "hybrid" },
	{ label = "Discrete", value = "discrete" },
}

local function gpu(s)
	if s.gpu_mux == nil then
		return nil
	end
	local active = s.gpu_active or s.gpu_mux
	local summary = (active == "discrete" and "Discrete") or (s.dgpu == "off" and "Hybrid · RTX off") or "Hybrid · RTX on"
	local children = {
		choices(GPU_MODES, s.gpu_mux, function(value)
			act(function(st)
				st.gpu_mux = value
			end, { "gpu-mode", value })
		end),
	}
	if s.dgpu ~= nil then
		local canToggle = active == "hybrid" and s.gpu_mux == "hybrid"
		table.insert(children, ui.row({ gap = 8, align = "center" }, {
			ui.column({ gap = 2, flexGrow = 1 }, {
				ui.label({ text = "NVIDIA RTX", fontSize = 13 }),
				muted(canToggle and "Off saves the most power" or "Always on in Discrete mode"),
			}),
			ui.toggle({
				checked = s.dgpu ~= "off",
				enabled = canToggle,
				onChange = function(v)
					local on = v == "true"
					act(function(st)
						st.dgpu = on and "on" or "off"
					end, { "rtx", on and "on" or "off" })
				end,
			}),
		}))
	end
	if s.gpu_mux ~= active then
		table.insert(children, ui.label({
			text = "Restart to switch to " .. capital(s.gpu_mux),
			fontSize = 12,
			color = "error",
		}))
	end
	return card("cpu", "GPU", muted(summary), children)
end

local CHARGE = {
	{ label = "60 %", value = "60" },
	{ label = "80 %", value = "80" },
	{ label = "100 %", value = "100" },
}

local function chargeLimit(s)
	local limit = s.charge_limit or ""
	local children = {
		choices(CHARGE, limit, function(value)
			act(function(st)
				st.charge_limit = value
			end, { "charge-limit", value })
		end),
	}
	if limit ~= "" and not find(CHARGE, function(o)
		return o.value == limit
	end) then
		table.insert(children, muted("Now " .. limit .. " %, set in the settings window"))
	end
	local once = ui.button({
		text = "Full charge once",
		variant = "ghost",
		controlSize = "sm",
		tooltip = "Charge to 100 % this time, then back to the limit",
		onClick = function()
			run({ "charge-once" })
		end,
	})
	return card("battery-charging", "Charge limit", once, children, true)
end

-- Sound modes of the g14d speaker processing: a profile picker, then its options (IEQ, Custom toggles).
local function soundModes(s, enabled)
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
				enabled = enabled,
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
		if #options > 1 and enabled then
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


local function output(s)
	local children = deviceControls(s, "output")
	local speakers = s.default_output == G14D_SINK
	for _, c in ipairs(soundModes(s, speakers)) do
		table.insert(children, c)
	end
	if not speakers then
		table.insert(children, muted("Sound modes only apply to the laptop speakers"))
	end
	return card("volume", "Output", nil, children)
end

local function input(s)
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
	return card("microphone", "Input", nil, children, true)
end

local function rowLabel(text)
	return ui.label({ text = text, fontSize = 13, width = 72 })
end

-- Keyboard brightness and the Slash bar. When Slash plays on its own (boot, sleep…) is in the settings window.
local function lighting(s)
	local children = {}
	if s.keyboard ~= nil then
		table.insert(children, ui.row({ gap = 10, align = "center" }, {
			rowLabel("Keyboard"),
			choices(KEYBOARD, s.keyboard, function(value)
				act(function(st)
					st.keyboard = value
				end, { "keyboard", value })
			end, true),
		}))
	end
	if s.slash ~= nil then
		local modes = {}
		for name in string.gmatch(s.slash_modes or "", "[^,]+") do
			table.insert(modes, name)
		end
		local _, modeIndex = find(modes, function(m)
			return m == s.slash_mode
		end)
		local on = s.slash == "on"
		local raw = tonumber(s.slash_brightness or "") or 0
		local bright = (dragging and dragging.kind == "slash") and dragging.value or math.floor(raw * 100 / 255 + 0.5)
		table.insert(children, ui.row({ gap = 10, align = "center" }, {
			rowLabel("Slash"),
			ui.toggle({
				checked = on,
				onChange = function(v)
					local value = v == "true" and "on" or "off"
					act(function(st)
						st.slash = value
					end, { "slash", value })
				end,
			}),
			ui.select({
				options = modes,
				selectedIndex = (modeIndex or 1) - 1,
				onChange = function(i, _text)
					local name = modes[tonumber(i) + 1]
					if name then
						act(function(st)
							st.slash_mode = name
						end, { "slash-mode", name })
					end
				end,
			}),
			ui.glyph({ name = "sun-low", size = 14, color = "on_surface_variant" }),
			ui.slider({
				min = 0,
				max = 100,
				step = 1,
				value = bright,
				flexGrow = 1,
				onChange = function(v)
					dragging = { kind = "slash", value = tonumber(v) or bright }
					render()
				end,
				onDragEnd = function(v)
					local pct = tonumber(v) or (dragging and dragging.value) or bright
					dragging = nil
					local value = tostring(math.floor(pct * 255 / 100 + 0.5))
					act(function(st)
						st.slash_brightness = value
					end, { "slash-brightness", value })
				end,
			}),
			ui.label({ text = "Interval", fontSize = 12, color = "on_surface_variant" }),
			ui.row({ width = 150 }, {
				choices(INTERVALS, s.slash_interval, function(value)
					act(function(st)
						st.slash_interval = value
					end, { "slash-interval", value })
				end),
			}),
		}))
	end
	if #children == 0 then
		return nil
	end
	return card("bulb", "Lighting", muted("When Slash plays on its own: in settings"), children)
end

function render()
	local s = state
	local children = { header(s) }
	if s == nil then
		table.insert(children, card("hourglass", "Starting", nil, { muted("Waiting for g14d-shell…") }))
	elseif s.asusd_error then
		table.insert(children, card("alert-triangle", "asusd", nil, { muted(s.asusd_error) }))
	else
		-- Power on the left, sound on the right; both columns end level, lighting runs underneath.
		local left = { performance(s) }
		local g = gpu(s)
		if g then
			table.insert(left, g)
		end
		table.insert(left, chargeLimit(s))
		table.insert(children, ui.row({ gap = 10, align = "stretch" }, {
			ui.column({ gap = 10, flexGrow = 1, minWidth = 0, align = "stretch" }, left),
			ui.column({ gap = 10, flexGrow = 1, minWidth = 0, align = "stretch" }, { output(s), input(s) }),
		}))
		local light = lighting(s)
		if light then
			table.insert(children, light)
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
