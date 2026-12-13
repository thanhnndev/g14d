-- Quick settings panel. State comes from the service (g14d-shell watch); every change goes through
-- `g14d-shell set …`, and the watch brings the new state back, so the panel never guesses.
local shell = noctalia.getConfig("shell_path") or "g14d-shell"
local gui = noctalia.getConfig("gui_path") or "g14d-gui"

-- ui.segmented: selectedIndex counts from 0; onChange gets (index, value), and we act on the value.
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

local state = nil
local lastError = nil

local function parse(block)
	if type(block) ~= "string" then
		return nil
	end
	local s = { presets = {} }
	for line in string.gmatch(block, "[^\n]+") do
		local key, value = string.match(line, "^([%w_]+)=(.*)$")
		if key == "preset" then
			local id, profile, name = string.match(value, "^([^|]*)|([^|]*)|(.*)$")
			table.insert(s.presets, { id = id, profile = profile, name = name })
		elseif key then
			s[key] = value
		end
	end
	return s
end

local function indexOf(list, value)
	for i, v in ipairs(list) do
		if v == value then
			return i
		end
	end
	return nil
end

-- 0-based index of the option with this value, for ui.segmented.
local function selectedOf(options, value)
	for i, o in ipairs(options) do
		if o.value == value then
			return i - 1
		end
	end
	return -1
end

local function run(argv)
	local cmd = { shell }
	for _, a in ipairs(argv) do
		table.insert(cmd, a)
	end
	noctalia.runAsync(cmd, function(result)
		if result.exitCode ~= 0 then
			lastError = result.stderr ~= "" and result.stderr or ("exit " .. tostring(result.exitCode))
		else
			lastError = nil
		end
		render()
	end)
end

local function muted(text)
	return ui.label({ text = text, fontSize = 12, color = "on_surface_variant" })
end

local function card(children)
	return ui.column({ fill = "surface_container", radius = 12, padding = 12, gap = 8 }, children)
end

local function header(title, right)
	return ui.row({ justify = "space_between", align = "center" }, {
		muted(title),
		right or ui.spacer({}),
	})
end

-- Speaker profiles in daemon order, and the options (presets) of the current profile.
local function speakerModel(s)
	local profiles, current = {}, nil
	for _, p in ipairs(s.presets) do
		if not indexOf(profiles, p.profile) then
			table.insert(profiles, p.profile)
		end
		if p.id == s.speaker then
			current = p
		end
	end
	local options = {}
	if current then
		for _, p in ipairs(s.presets) do
			if p.profile == current.profile then
				local short = string.match(p.name, " · (.*)$") or "Default"
				table.insert(options, { label = short, value = p.id })
			end
		end
	end
	return profiles, current, options
end

local function firstPreset(s, profile)
	for _, p in ipairs(s.presets) do
		if p.profile == profile then
			return p.id
		end
	end
end

local function performanceCard(s)
	return card({
		header("Performance", muted(s.on_battery == "true" and "on battery" or "on AC")),
		ui.segmented({
			options = PROFILES,
			selectedIndex = selectedOf(PROFILES, s.profile),
			onChange = function(_index, value)
				run({ "set", "profile", value })
			end,
		}),
	})
end

local function speakerCard(s)
	if s.speaker == nil then
		return card({
			header("Speakers", muted("daemon not running")),
			muted(s.speaker_error or ""),
		})
	end
	local profiles, current, options = speakerModel(s)
	local status = s.speaker_running == "true" and "running" or "stopped"
	local rows, row = {}, {}
	for _, profile in ipairs(profiles) do
		table.insert(row, ui.button({
			text = profile,
			controlSize = "sm",
			variant = (current and current.profile == profile) and "primary" or "outline",
			onClick = function()
				run({ "set", "speaker", firstPreset(s, profile) })
			end,
		}))
		if #row == 4 then
			table.insert(rows, ui.row({ gap = 6 }, row))
			row = {}
		end
	end
	if #row > 0 then
		table.insert(rows, ui.row({ gap = 6 }, row))
	end
	local children = { header("Speakers", muted(status)) }
	for _, r in ipairs(rows) do
		table.insert(children, r)
	end
	if #options > 1 then
		table.insert(children, ui.segmented({
			options = options,
			selectedIndex = selectedOf(options, s.speaker),
			onChange = function(_index, value)
				run({ "set", "speaker", value })
			end,
		}))
	end
	if s.speaker_error and s.speaker_error ~= "" then
		table.insert(children, ui.label({ text = s.speaker_error, fontSize = 12, color = "error" }))
	end
	return card(children)
end

local function tile(title, value, detail)
	return ui.column({ fill = "surface_container", radius = 12, padding = 12, gap = 4, flexGrow = 1 }, {
		muted(title),
		ui.label({ text = value, fontSize = 16, fontWeight = "medium" }),
		detail,
	})
end

local function tilesRow(s)
	local gpu = s.gpu_mux == "discrete" and "Discrete" or "Hybrid"
	local dgpu = muted(s.dgpu == "off" and "RTX off" or "RTX on")
	local charge = (s.charge_limit or "?") .. " %"
	local once = ui.button({
		text = "Full charge once",
		tooltip = "Charge to 100 % this time, then back to the limit",
		variant = "ghost",
		controlSize = "sm",
		onClick = function()
			run({ "set", "charge-once" })
		end,
	})
	return ui.row({ gap = 8 }, {
		tile("GPU", gpu, dgpu),
		tile("Charge limit", charge, once),
	})
end

local function keyboardCard(s)
	if s.keyboard == nil then
		return nil
	end
	return card({
		header("Keyboard"),
		ui.segmented({
			options = KEYBOARD,
			selectedIndex = selectedOf(KEYBOARD, s.keyboard),
			onChange = function(_index, value)
				run({ "set", "keyboard", value })
			end,
		}),
	})
end

function render()
	local s = state
	local children = {}
	local battery = ""
	if s and s.battery and s.battery ~= "" then
		battery = (s.on_battery == "true" and "On battery · " or "Plugged in · ") .. s.battery .. " %"
	end
	table.insert(children, ui.row({ justify = "space_between", align = "center" }, {
		ui.label({ text = "g14d", fontSize = 16, fontWeight = "semibold" }),
		muted(battery),
	}))
	if s == nil then
		table.insert(children, card({ muted("Waiting for g14d-shell…") }))
	elseif s.asusd_error then
		table.insert(children, card({ header("asusd"), muted(s.asusd_error) }))
	else
		table.insert(children, performanceCard(s))
		table.insert(children, speakerCard(s))
		table.insert(children, tilesRow(s))
		local kb = keyboardCard(s)
		if kb then
			table.insert(children, kb)
		end
	end
	if lastError then
		table.insert(children, ui.label({ text = lastError, fontSize = 12, color = "error" }))
	end
	table.insert(children, ui.row({ justify = "space_between", align = "center" }, {
		ui.button({
			text = "Open settings",
			variant = "ghost",
			controlSize = "sm",
			onClick = function()
				noctalia.runAsync({ gui })
				panel.close()
			end,
		}),
		muted(s and s.asusd and ("asusd " .. s.asusd) or ""),
	}))
	panel.render(ui.column({ padding = 4, gap = 10, align = "stretch" }, children))
end

noctalia.state.watch("block", function(block)
	state = parse(block)
	render()
end)

function onOpen(_context)
	state = parse(noctalia.state.get("block"))
	render()
end
