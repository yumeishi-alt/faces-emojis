// Copyright (c) 2024, The Emergent Authors. All rights reserved.
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

// faces: This project explores how sensory inputs
// (in this case simple cartoon faces) can be categorized
// in multiple different ways, to extract the relevant information
// and collapse across the irrelevant.
// It allows you to explore both bottom-up processing from face image
// to categories, and top-down processing from category values to
// face images (imagery), including the ability to dynamically iterate
// both bottom-up and top-down to cleanup partial inputs
// (partially occluded face images).

// PROJECT:
// In this project, I am aiming to create a new dataset of simple emojis
// that represent various emotions. Expanding up on the preexisting baseline emotion detector,
// I want to include a wider range of emotions such as happy, sad, anger, surprise, and neutrality.
// The goal is to train a neural network to accurately classify these emotions based on facial features.
// Additionally, I plan to explore techniques for improving classification accuracy,
// such as data augmentation, hyperparameter tuning, and potentially incorporating transfer learning from pre-trained models.
// I would then like to use the network's learned representations of emotions and see if they are still able
// to recognize emotions on a different emoji skeleton (essentially a different person).
// This helps to test the generalizability of the model, and see how the model weighs specific facial features.

// The default faces simulation is a fixed-weight model that is used to illustrtate attractor dynamics, pattern completion, and top-down vs bottom-up processing.
// There is no training loop to optimize weights -- the weights are pre-trained and loaded from a file.
// If possible, I would like to modify the code to include a training loop that optimizes the weights based on the new emoji dataset.
// That way, I can see how well the model learns to classify the new emotions, and how the learned weights affect the model's performance on both the training and generalization tasks.

package main

//go:generate core generate -add-types

import (
	"embed"

	"cogentcore.org/core/base/errors"
	"cogentcore.org/core/core"
	"cogentcore.org/core/enums"
	"cogentcore.org/core/icons"
	"cogentcore.org/core/math32"
	"cogentcore.org/core/tree"
	"cogentcore.org/lab/base/randx"
	"github.com/emer/emergent/v2/egui"
	"github.com/emer/emergent/v2/elog"
	"github.com/emer/emergent/v2/emer"
	"github.com/emer/emergent/v2/env"
	"github.com/emer/emergent/v2/estats"
	"github.com/emer/emergent/v2/etime"
	"github.com/emer/emergent/v2/looper"
	"github.com/emer/emergent/v2/netview"
	"github.com/emer/emergent/v2/params"
	"github.com/emer/emergent/v2/paths"
	"github.com/emer/etensor/tensor/stats/clust"
	"github.com/emer/etensor/tensor/table"
	"github.com/emer/leabra/v2/leabra"
)

//go:embed emoji_data.tsv emoji_new_identity_data.tsv
var content embed.FS

//go:embed *.png README.md
var readme embed.FS

func main() {
	sim := &Sim{}
	sim.New()
	sim.ConfigAll()
	sim.RunGUI()
}

// ParamSets is the default set of parameters.
// Base is always applied, and others can be optionally
// selected to apply on top of that.
var ParamSets = params.Sets{
	"Base": {
		{Sel: "Path", Desc: "enable learning", // enabling learning to make the network trainable
			Params: params.Params{
				"Path.Learn.Learn": "true",
			}},
		{Sel: "Layer", Desc: "fix expected activity levels, reduce leak",
			Params: params.Params{
				"Layer.Inhib.ActAvg.Init":  "0.15",
				"Layer.Inhib.ActAvg.Fixed": "true",
				"Layer.Act.Gbar.L":         "0.1", // needs lower leak
			}},
		{Sel: "#Input", Desc: "specific inhibition",
			Params: params.Params{
				"Layer.Inhib.Layer.Gi": "2.0",
				"Layer.Act.Clamp.Hard": "false",
				"Layer.Act.Clamp.Gain": "0.2",
			}},
		// {Sel: "#Identity", Desc: "specific inhbition",
		// 	Params: params.Params{
		// 		"Layer.Inhib.Layer.Gi": "3.6",
		// 	}},
		// {Sel: "#Gender", Desc: "specific inhbition",
		// 	Params: params.Params{
		// 		"Layer.Inhib.Layer.Gi": "1.6",
		// 	}},
		{Sel: "#Emotion", Desc: "specific inhbition",
			Params: params.Params{
				"Layer.Inhib.Layer.Gi": "1.3",
			}},
	},
	"Train": {
		{Sel: "Path", Desc: "enable learning during training",
			Params: params.Params{
				"Path.Learn.Learn": "true",
			}},
	},
	"Test": {
		{Sel: "Path", Desc: "disable learning during testing",
			Params: params.Params{
				"Path.Learn.Learn": "false",
			}},
	},
}

// Sim encapsulates the entire simulation model, and we define all the
// functionality as methods on this struct.  This structure keeps all relevant
// state information organized and available without having to pass everything around
// as arguments to methods, and provides the core GUI interface (note the view tags
// for the fields which provide hints to how things should be displayed).
type Sim struct {

	// the network -- click to view / edit parameters for layers, paths, etc
	Net *leabra.Network `new-window:"+" display:"no-inline"`

	// network parameter management
	Params emer.NetParams `display:"add-fields"`

	// contains looper control loops for running sim
	Loops *looper.Stacks `display:"-"`

	// contains computed statistic values
	Stats estats.Stats `display:"-"`

	// Contains all the logs and information about the logs.'
	Logs elog.Logs `display:"+"`

	// I am commenting out the original patterns to use the new training and test patterns instead.
	// the patterns to use
	// Patterns *table.Table `new-window:"+" display:"no-inline"`

	// the partial patterns to use
	// PartialPatterns *table.Table `new-window:"+" display:"no-inline"`

	// creating training patterns (new addition)
	TrainPatterns *table.Table `new-window:"+" display:"no-inline"`

	// creating test patterns (new addition)
	TestPatterns *table.Table `new-window:"+" display:"no-inline"`

	// Environments
	Envs env.Envs `display:"-"`

	// leabra timing parameters and state
	Context leabra.Context `display:"-"`

	// netview update parameters
	ViewUpdate netview.ViewUpdate `display:"add-fields"`

	// manages all the gui elements
	GUI egui.GUI `display:"-"`

	// a list of random seeds to use for each run
	RandSeeds randx.Seeds `display:"-"`
}

// New creates new blank elements and initializes defaults
func (ss *Sim) New() {
	ss.Defaults()
	ss.Net = leabra.NewNetwork("Emojis")
	ss.Params.Config(ParamSets, "", "", ss.Net)
	ss.Stats.Init()
	// ss.Patterns = &table.Table{}
	// ss.PartialPatterns = &table.Table{}
	// initializing training and test patterns
	ss.TrainPatterns = &table.Table{}
	ss.TestPatterns = &table.Table{}
	// ss.Envs = env.NewEnvs()
	ss.RandSeeds.Init(100) // max 100 runs
	ss.InitRandSeed(0)
	ss.Context.Defaults()
}

func (ss *Sim) Defaults() {
}

//////////////////////////////////////////////////////////////////////////////
// 		Configs

// ConfigAll configures all the elements using the standard functions
func (ss *Sim) ConfigAll() {
	ss.OpenPatterns()
	ss.ConfigEnv()
	ss.ConfigNet(ss.Net)
	ss.ConfigLogs()
	ss.ConfigLoops()
}

func (ss *Sim) ConfigEnv() {
	// Can be called multiple times -- don't re-create
	trn := ss.Envs.ByMode(etime.Train)
	var trnFT *env.FixedTable
	if trn != nil {
		trnFT = trn.(*env.FixedTable)
	} else {
		trnFT = &env.FixedTable{}
		trnFT.Name = etime.Train.String()
		ss.Envs.Add(trnFT)
	}

	// setting up training environment
	trnFT.Config(table.NewIndexView(ss.TrainPatterns))
	trnFT.Sequential = false
	trnFT.Init(0)

	tst := ss.Envs.ByMode(etime.Test)
	var tstFT *env.FixedTable
	if tst != nil {
		tstFT = tst.(*env.FixedTable)
	} else {
		tstFT = &env.FixedTable{}
		tstFT.Name = etime.Test.String()
		ss.Envs.Add(tstFT)
	}

	// setting up testing environment
	tstFT.Config(table.NewIndexView(ss.TestPatterns))
	tstFT.Sequential = true
	tstFT.Init(0)
}

func (ss *Sim) ConfigNet(net *leabra.Network) {
	net.SetRandSeed(ss.RandSeeds[0]) // init new separate random seed, using run = 0

	inp := net.AddLayer2D("Input", 16, 16, leabra.InputLayer)
	inp.Doc = "Input represents visual image inputs in a simple cartoon form."
	emo := net.AddLayer2D("Emotion", 1, 5, leabra.CompareLayer)
	emo.Doc = "Emotion has synaptic weights that detect the facial features in the eyes and mouth that specifically reflect emotions."
	// gend := net.AddLayer2D("Gender", 1, 2, leabra.CompareLayer)
	// gend.Doc = "Gender has synaptic weights that detect the hair and face features that discriminate male vs female gender in this simplified cartoon set of inputs."
	// iden := net.AddLayer2D("Identity", 1, 10, leabra.CompareLayer)
	// iden.Doc = "Identity detects individual faces."

	// since I will only be working with emotion, I am commenting out the gender and identity components.

	full := paths.NewFull()

	net.BidirConnectLayers(inp, emo, full)
	// net.BidirConnectLayers(inp, gend, full)
	// net.BidirConnectLayers(inp, iden, full)

	emo.PlaceAbove(inp)
	// gend.PlaceAbove(inp)
	// gend.Pos.XAlign = relpos.Right
	// iden.PlaceBehind(emo, 4)
	// iden.Pos.XOffset = 3

	net.Build()
	net.Defaults()
	ss.ApplyParams()
	ss.InitWeights(net)
}

// InitWeights initializes weights to digit 8
func (ss *Sim) InitWeights(net *leabra.Network) {
	net.InitWeights()
	// net.OpenWeightsFS(content, "faces.wts")
}

func (ss *Sim) ApplyParams() {
	ss.Params.SetAll()
}

// SetInput sets whether the input to the network comes in bottom-up
// (Input layer) or top-down (Higher-level category layers)
func (ss *Sim) SetInput(topDown bool) { //types:add
	inp := ss.Net.LayerByName("Input")
	emo := ss.Net.LayerByName("Emotion")
	// gend := ss.Net.LayerByName("Gender")
	// iden := ss.Net.LayerByName("Identity")
	if topDown {
		inp.Type = leabra.CompareLayer
		emo.Type = leabra.InputLayer
		// gend.Type = leabra.InputLayer
		// iden.Type = leabra.InputLayer
	} else {
		inp.Type = leabra.InputLayer
		emo.Type = leabra.CompareLayer
		// gend.Type = leabra.CompareLayer
		// iden.Type = leabra.CompareLayer
	}
}

// SetPatterns selects which patterns to present: full or partial faces
// func (ss *Sim) SetPatterns(partial bool) { //types:add
// 	ev := ss.Envs.ByMode(etime.Test).(*env.FixedTable)
// 	if partial {
// 		ev.Table = table.NewIndexView(ss.PartialPatterns)
// 		ev.Init(0)
// 	} else {
// 		ev.Table = table.NewIndexView(ss.Patterns)
// 		ev.Init(0)
// 	}
// }

////////////////////////////////////////////////////////////////////////////////
// 	    Init, utils

// Init restarts the run, and initializes everything, including network weights
// and resets the epoch log table
func (ss *Sim) Init() {
	ss.Loops.ResetCounters()
	ss.InitRandSeed(0)
	ss.GUI.StopNow = false
	ss.ApplyParams()
	ss.NewRun()
	ss.ViewUpdate.RecordSyns()
	ss.ViewUpdate.Update()
}

// InitRandSeed initializes the random seed based on current training run number
func (ss *Sim) InitRandSeed(run int) {
	ss.RandSeeds.Set(run)
	ss.RandSeeds.Set(run, &ss.Net.Rand)
}

// ConfigLoops configures the control loops: Training, Testing
func (ss *Sim) ConfigLoops() {
	ls := looper.NewStacks()

	trnEnv := ss.Envs.ByMode(etime.Train).(*env.FixedTable)
	ntrn := trnEnv.Table.Len()

	tstEnv := ss.Envs.ByMode(etime.Test).(*env.FixedTable)
	ntst := tstEnv.Table.Len()

	ls.AddStack(etime.Train).
		AddTime(etime.Epoch, 50).
		AddTime(etime.Trial, ntrn).
		AddTime(etime.Cycle, 20)

	// starting with 50 epochs for training to allow the network to learn the new emoji dataset.

	ls.AddStack(etime.Test).
		AddTime(etime.Epoch, 1).
		AddTime(etime.Trial, ntst).
		AddTime(etime.Cycle, 20)

	leabra.LooperStdPhases(ls, &ss.Context, ss.Net, 15, 19)
	leabra.LooperSimCycleAndLearn(ls, ss.Net, &ss.Context, &ss.ViewUpdate) // std algo code

	ls.Stacks[etime.Train].OnInit.Add("Init", func() { ss.Init() })
	// Since I want to train the network, I am only initializing on the training stack.
	// ls.Stacks[etime.Test].OnInit.Add("Init", func() { ss.Init() })
	ls.Stacks[etime.Train].Loops[etime.Epoch].OnStart.Add("TrainLearnOn", func() {
		if err := ss.Params.SetAllSheet("Train"); err != nil {
			errors.Log(err)
		}
	}) // I want learning to be off during testing

	ls.Stacks[etime.Test].Loops[etime.Epoch].OnStart.Add("TestLearnOff", func() {
		if err := ss.Params.SetAllSheet("Test"); err != nil {
			errors.Log(err)
		}
	}) // I want learning to be on during training

	for m := range ls.Stacks {
		stack := ls.Stacks[m]
		stack.Loops[etime.Trial].OnStart.Add("ApplyInputs", func() {
			ss.ApplyInputs()
		})
	}

	/////////////////////////////////////////////
	// Logging

	ls.AddOnEndToAll("Log", func(mode, time enums.Enum) {
		ss.Log(mode.(etime.Modes), time.(etime.Times))
	})
	////////////////////////////////////////////
	// GUI

	leabra.LooperUpdateNetView(ls, &ss.ViewUpdate, ss.Net, ss.NetViewCounters)
	leabra.LooperUpdatePlots(ls, &ss.GUI)
	ls.Stacks[etime.Train].OnInit.Add("GUI-Init", func() { ss.GUI.UpdateWindow() })
	ls.Stacks[etime.Test].OnInit.Add("GUI-Init", func() { ss.GUI.UpdateWindow() })

	ss.Loops = ls
}

// ApplyInputs applies input patterns from given environment.
// It is good practice to have this be a separate method with appropriate
// args so that it can be used for various different contexts
// (training, testing, etc).
func (ss *Sim) ApplyInputs() {
	ctx := &ss.Context
	net := ss.Net
	ev := ss.Envs.ByMode(ctx.Mode).(*env.FixedTable)
	ev.Step()
	lays := net.LayersByType(leabra.InputLayer, leabra.CompareLayer)
	net.InitExt()
	ss.Stats.SetString("TrialName", ev.TrialName.Cur)
	for _, lnm := range lays {
		ly := ss.Net.LayerByName(lnm)
		pats := ev.State(ly.Name)
		if pats != nil {
			ly.ApplyExt(pats)
		}
	}
}

// NewRun intializes a new run of the model, using the TrainEnv.Run counter
// for the new run value
func (ss *Sim) NewRun() {
	ctx := &ss.Context
	// adding train to each function that needs it
	ss.Envs.ByMode(etime.Train).Init(0)
	ss.Envs.ByMode(etime.Test).Init(0)
	ctx.Reset()
	ctx.Mode = etime.Train
	ss.InitWeights(ss.Net)
	ss.InitStats()
	ss.StatCounters()
	ss.Logs.ResetLog(etime.Test, etime.Epoch)
}

/////////////////////////////////////////////////////////////////////////
//   Patterns

func (ss *Sim) OpenPatterns() {
	tr := ss.TrainPatterns
	tr.SetMetaData("name", "EmojisTrain")
	tr.SetMetaData("desc", "Emoji training patterns")
	errors.Log(tr.OpenFS(content, "emoji_data.tsv", table.Tab))

	ts := ss.TestPatterns
	ts.SetMetaData("name", "EmojisTest")
	ts.SetMetaData("desc", "Emoji test patterns")
	errors.Log(ts.OpenFS(content, "emoji_new_identity_data.tsv", table.Tab))

	// I am replacing the orginal faces pattern with the new emoji dataset.

	// dt := ss.Patterns
	// dt.SetMetaData("name", "Faces")
	// dt.SetMetaData("desc", "Face testing patterns")
	// errors.Log(dt.OpenFS(content, "faces.tsv", table.Tab))

	// dt = ss.PartialPatterns
	// dt.SetMetaData("name", "FacesPartial")
	// dt.SetMetaData("desc", "Patrial face testing patterns")
	// errors.Log(dt.OpenFS(content, "partial_faces.tsv", table.Tab))
}

////////////////////////////////////////////////////////////////////////////////////////////
// 		Stats

// InitStats initializes all the statistics.
// called at start of new run
func (ss *Sim) InitStats() {
	ss.Stats.SetString("TrialName", "")
}

// StatCounters saves current counters to Stats, so they are available for logging etc
// Also saves a string rep of them for ViewUpdate.Text
func (ss *Sim) StatCounters() {
	ctx := &ss.Context
	mode := ctx.Mode
	ss.Loops.Stacks[mode].CountersToStats(&ss.Stats)
	trl := ss.Stats.Int("Trial")
	ss.Stats.SetInt("Trial", trl)
	ss.Stats.SetInt("Cycle", int(ctx.Cycle))
}

func (ss *Sim) NetViewCounters(tm etime.Times) {
	if ss.ViewUpdate.View == nil {
		return
	}
	if tm == etime.Trial {
		ss.TrialStats() // get trial stats for current di
	}
	ss.StatCounters()
	ss.ViewUpdate.Text = ss.Stats.Print([]string{"Trial", "TrialName", "Cycle"})
}

// TrialStats computes the trial-level statistics.
// Aggregation is done directly from log data.
func (ss *Sim) TrialStats() {
}

//////////////////////////////////////////////////////////////////////////////
// 		Logging

func (ss *Sim) ConfigLogs() {
	ss.Logs.AddCounterItems(etime.Trial, etime.Cycle)
	ss.Logs.AddStatStringItem(etime.Train, etime.Trial, "TrialName")
	ss.Logs.AddStatStringItem(etime.Test, etime.Trial, "TrialName")

	ss.Logs.AddLayerTensorItems(ss.Net, "Act", etime.Train, etime.Trial, "InputLayer", "CompareLayer")
	ss.Logs.AddLayerTensorItems(ss.Net, "Act", etime.Test, etime.Trial, "InputLayer", "CompareLayer")

	ss.Logs.CreateTables()
	ss.Logs.SetContext(&ss.Stats, ss.Net)
	ss.Logs.NoPlot(etime.Train, etime.Cycle)
	ss.Logs.NoPlot(etime.Test, etime.Cycle)

	ss.Logs.PlotItems("Emotion_Act") // emotion layer activations
}

// Log is the main logging function, handles special things for different scopes
func (ss *Sim) Log(mode etime.Modes, time etime.Times) {
	ctx := &ss.Context
	if mode != etime.Analyze {
		ctx.Mode = mode // Also set specifically in a Loop callback.
	}
	dt := ss.Logs.Table(mode, time)
	if dt == nil {
		return
	}
	row := dt.Rows

	switch {
	case time == etime.Cycle:
		return
	case time == etime.Trial:
		ss.TrialStats()
		ss.StatCounters()
	}

	ss.Logs.LogRow(mode, time, row) // also logs to file, etc
}

// ClusterPlots computes all the cluster plots from the faces input data.
func (ss *Sim) ClusterPlots() {
	ptix := table.NewIndexView(ss.TrainPatterns)
	estats.ClusterPlot(ss.GUI.PlotByName("ClustEmojis"), ptix, "Input", "Name", clust.MinDist)
	estats.ClusterPlot(ss.GUI.PlotByName("ClustEmote"), ptix, "Emotion", "Name", clust.MinDist)
	// estats.ClusterPlot(ss.GUI.PlotByName("ClustGend"), ptix, "Gender", "Name", clust.MinDist)
	// estats.ClusterPlot(ss.GUI.PlotByName("ClustIdent"), ptix, "Identity", "Name", clust.MinDist)
	// ss.ProjectionPlot()
}

// func (ss *Sim) ProjectionPlot() {
// rvec0 := ss.Stats.F32Tensor("rvec0")
// rvec1 := ss.Stats.F32Tensor("rvec1")
// rvec0.SetShape([]int{256})
// rvec1.SetShape([]int{256})
// for i := range rvec1.Values {
// 	rvec0.Values[i] = .15 * (2*rand.Float32() - 1)
// 	rvec1.Values[i] = .15 * (2*rand.Float32() - 1)
// }

// tst := ss.Logs.Table(etime.Test, etime.Trial)
// nr := tst.Rows
// dt := ss.Logs.MiscTable("ProjectionTable")
// ss.ConfigProjectionTable(dt)

// for r := 0; r < nr; r++ {
// 	// single emotion dimension from sad to happy
// 	emote := 0.5*tst.TensorFloat1D("Emotion_Act", r, 0) + -0.5*tst.TensorFloat1D("Emotion_Act", r, 1)
// 	emote += .1 * (2*rand.Float64() - 1) // some jitter so labels are readable
// 	// single geneder dimension from male to femail
// 	gend := 0.5*tst.TensorFloat1D("Gender_Act", r, 0) + -0.5*tst.TensorFloat1D("Gender_Act", r, 1)
// 	gend += .1 * (2*rand.Float64() - 1) // some jitter so labels are readable
// 	input := tst.Tensor("Input_Act", r).(*tensor.Float32)
// 	rprjn0 := metric.InnerProduct32(rvec0.Values, input.Values)
// 	rprjn1 := metric.InnerProduct32(rvec1.Values, input.Values)
// 	dt.SetFloat("Trial", r, tst.Float("Trial", r))
// 	dt.SetString("TrialName", r, tst.StringValue("TrialName", r))
// 	dt.SetFloat("GendPrjn", r, gend)
// 	dt.SetFloat("EmotePrjn", r, emote)
// 	dt.SetFloat("RndPrjn0", r, float64(rprjn0))
// 	dt.SetFloat("RndPrjn1", r, float64(rprjn1))
// }

// plt := ss.GUI.PlotByName("ProjectionRandom")
// plt.Options.Title = "Face Random Projection Plot"
// plt.Options.XAxis = "RndPrjn0"
// plt.SetTable(dt)
// plt.Options.Lines = false
// plt.Options.Points = true
// // order of params: on, fixMin, min, fixMax, max
// plt.SetColumnOptions("TrialName", plotcore.On, plotcore.FloatMin, 0, plotcore.FloatMax, 0)
// plt.SetColumnOptions("GendPrjn", plotcore.Off, plotcore.FixMin, -1, plotcore.FixMax, 1)
// plt.SetColumnOptions("RndPrjn0", plotcore.Off, plotcore.FloatMin, -1, plotcore.FloatMax, 1)
// plt.SetColumnOptions("RndPrjn1", plotcore.On, plotcore.FloatMin, -1, plotcore.FloatMax, 1)

// plt = ss.GUI.PlotByName("ProjectionEmoteGend")
// plt.Options.Title = "Face Emotion / Gender Projection Plot"
// plt.Options.XAxis = "GendPrjn"
// plt.SetTable(dt)
// plt.Options.Lines = false
// plt.Options.Points = true
// // order of params: on, fixMin, min, fixMax, max
// plt.SetColumnOptions("TrialName", plotcore.On, plotcore.FloatMin, 0, plotcore.FloatMax, 0)
// plt.SetColumnOptions("GendPrjn", plotcore.Off, plotcore.FixMin, -1, plotcore.FixMax, 1)
// plt.SetColumnOptions("EmotePrjn", plotcore.On, plotcore.FixMin, -1, plotcore.FixMax, 1)
// }

// func (ss *Sim) ConfigProjectionTable(dt *table.Table) {
// dt.SetMetaData("name", "ProjectionTable")
// dt.SetMetaData("desc", "projection of data onto dimension")
// dt.SetMetaData("read-only", "true")

// if dt.NumColumns() == 0 {
// 	dt.AddIntColumn("Trial")
// 	dt.AddStringColumn("TrialName")
// 	dt.AddFloat64Column("GendPrjn")
// 	dt.AddFloat64Column("EmotePrjn")
// 	dt.AddFloat64Column("RndPrjn0")
// 	dt.AddFloat64Column("RndPrjn1")
// }
// ev := ss.Envs.ByMode(etime.Test).(*env.FixedTable)
// nt := ev.Table.Len() // number in indexview
// dt.SetNumRows(nt)
// }

////////////////////////////////////////////////////////////////
// 		GUI

func (ss *Sim) ConfigNetView(nv *netview.NetView) {
	labs := []string{"happy", "sad", "angry", "surprised", "neutral"}
	nv.ConfigLabels(labs)

	emot := nv.LayerByName("Emotion")
	lab := nv.LabelByName(labs[0])
	lab.Pose = emot.Pose
	lab.Pose.Pos.X += .05
	lab.Pose.Pos.Y += .1
	lab.Pose.Scale.SetMulScalar(0.5)
	lab.Pose.RotateOnAxis(0, 1, 0, 180)

	nv.SceneXYZ().Camera.Pose.Pos.Set(0, 1.7, 2.37)
	nv.SceneXYZ().Camera.LookAt(math32.Vec3(0, 0, 0), math32.Vec3(0, 1, 0))
}

// ConfigGUI configures the Cogent Core GUI interface for this simulation.
func (ss *Sim) ConfigGUI() {
	// Emojis project description
	title := "Emojis"
	ss.GUI.MakeBody(ss, "emojis", title, `This project is based on how the emergent faces model explores how sensory inputs can be categorized in multiple different ways, to extract the relevant information and collapse across the irrelevant. It allows you to explore both bottom-up processing from face image to categories, and top-down processing from category values to face images (imagery). This iteration, "emojis", builds upon the "faces" model with a specific focus on recognizing a broader range of emotions. Furthermore, this model will actually train based on a given set of raw data inputs, rather than simulate based on fixed weights. This project also tests the model's ability to generalize across another type of emoji (in this case, a square face emoji with eyebrows instead of the original circle face emoji).  See <a href="https://github.com/yumeishi-alt/faces-emojis/blob/main/README.md">README.md on GitHub</a>.</p>`, readme)
	ss.GUI.CycleUpdateInterval = 10

	nv := ss.GUI.AddNetView("Network")
	nv.Options.MaxRecs = 300
	nv.Options.Raster.Max = 100
	nv.SetNet(ss.Net)
	ss.ViewUpdate.Config(nv, etime.Cycle, etime.Cycle)
	ss.GUI.ViewUpdate = &ss.ViewUpdate
	nv.Current()
	ss.ConfigNetView(nv)

	ss.GUI.AddPlots(title, &ss.Logs)

	ss.GUI.AddMiscPlotTab("ClustEmojis")
	ss.GUI.AddMiscPlotTab("ClustEmote")
	// ss.GUI.AddMiscPlotTab("ClustGend")
	// ss.GUI.AddMiscPlotTab("ClustIdent")
	// ss.GUI.AddMiscPlotTab("ProjectionRandom")
	// ss.GUI.AddMiscPlotTab("ProjectionEmoteGend")

	ss.GUI.FinalizeGUI(false)
}

func (ss *Sim) MakeToolbar(p *tree.Plan) {
	ss.GUI.AddLooperCtrl(p, ss.Loops)

	////////////////////////////////////////////////
	tree.Add(p, func(w *core.Separator) {})
	ss.GUI.AddToolbarItem(p, egui.ToolbarItem{Label: "Set Input",
		Icon:    icons.Image,
		Tooltip: "set whether the input comes from the bottom-up (Input layer) or top-down (higher-level Category layers)",
		Active:  egui.ActiveAlways,
		Func: func() {
			core.CallFunc(ss.GUI.Body, ss.SetInput)
		},
	})

	// We will not need to set patterns since we are using the new emoji dataset.
	// ss.GUI.AddToolbarItem(p, egui.ToolbarItem{Label: "Set Patterns",
	// 	Icon:    icons.Image,
	// 	Tooltip: "set which set of patterns to present: full or partial faces",
	// 	Active:  egui.ActiveAlways,
	// 	Func: func() {
	// 		core.CallFunc(ss.GUI.Body, ss.SetPatterns)
	// 	},
	// })
	ss.GUI.AddToolbarItem(p, egui.ToolbarItem{Label: "Cluster Plot",
		Icon:    icons.Image,
		Tooltip: "tests all the patterns and generates cluster plots and projections onto different dimensions",
		Active:  egui.ActiveAlways,
		Func: func() {
			ss.ClusterPlots()
		},
	})
	tree.Add(p, func(w *core.Separator) {})
	ss.GUI.AddToolbarItem(p, egui.ToolbarItem{Label: "README",
		Icon:    icons.FileMarkdown,
		Tooltip: "Opens your browser on the README file that contains instructions for how to run this model.",
		Active:  egui.ActiveAlways,
		Func: func() {
			core.TheApp.OpenURL("https://github.com/yumeishi-alt/faces-emojis/blob/main/README.md")
		},
	})
}

func (ss *Sim) RunGUI() {
	ss.Init()
	ss.ConfigGUI()
	ss.GUI.Body.RunMainWindow()
}
