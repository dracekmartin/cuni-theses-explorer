workspace "Theses Explorer" "Hybrid search, topic map and AI overview over the theses of Charles University." {

    !identifiers hierarchical

    model {
        user = person "User" "Student, visitor or teacher."
        operator = person "Operator" "Library or faculty staff running the service."
        maintainer = person "Maintainer" "Developer or researcher evolving the system."

        apiClient = softwareSystem "API client" "Scripts and other tools using the public API." "External"
        explorer = softwareSystem "Theses Explorer" "Hybrid search, topic map and AI overview over the theses of Charles University." {
            group "Serving" {
                webUi = container "Web UI" "Search, thesis detail, topic map and overview in the browser. Pages for maintainers and operators are not linked from the public part." "TypeScript, React"
                proxy = container "Reverse proxy" "HTTPS with the server certificate, static files of the web UI, limits on requests per IP address." "nginx"
                api = container "API" "Public REST API with the search core, overview and explanations as a library inside. Sends the topic map as one cached response per map version. Limits for expensive endpoints." "Python, FastAPI, explorer_api" {
                    endpoints = component "Search endpoints" "REST endpoints for search and for the chunks that show why a thesis was found. Behind a login for maintainers: the list of setups, the choice of a setup, the trace." "FastAPI, explorer_api"
                    loader = component "Setup loader" "Reads the setup files at start, checks them against the registry and the index manifests, builds one searcher per setup." "explorer"
                    registry = component "Registry" "Named searchers, steps, index builders, model adapters and language detectors with versions." "explorer"
                    wrapper = component "Platform wrapper" "Runs around every searcher: query safety check, query analysis, filters the searcher lacks, visibility guard, chunks on request, trace, short result cache." "explorer"
                    safety = component "Query safety check" "Stops or limits a query that looks for problematic places in theses. Small checks chosen by configuration." "explorer"
                    guard = component "Visibility guard" "Drops theses that are not public now, chunks of older versions and body chunks of theses whose text was locked." "explorer"
                    pipeline = component "PipelineSearcher" "The default searcher. Runs the step tree of a setup." "explorer"
                    analyzer = component "Query analyzer" "Turns the query text into a query: language with confidence or no language, lemmas, embeddings." "explorer"
                    sources = component "Candidate sources" "Leaf steps: dense vectors, a lexical index, metadata chunks or sparse token weights of one index build, or another searcher." "explorer"
                    ranking = component "Ranking steps" "Fusion, aggregation, passage selection, reranking, filters, routers." "explorer"
                    dspaceSearcher = component "DSpace searcher" "The whole search delegated to the search of DSpace. Other searchers take the same place." "explorer"
                    adapters = component "Model adapters" "HTTP adapters of EmbeddingProvider, SparseEncoder and Reranker." "explorer"
                    answerEndpoints = component "Overview and map endpoints" "REST endpoints for the overview, the explanation of a neighbor edge, the topic map of one version and the neighbors of a thesis." "FastAPI, explorer_api"
                    overview = component "Overview" "Answers a question from the theses the search found: selects chunks, lets an LLM write an answer with citations, keeps only verified claims." "explorer"
                    gates = component "Gates" "Small checks that let an overview through or stop it with a reason. The safety gate cannot be switched off." "explorer"
                    explanations = component "Explanations" "Explain what two neighboring theses share, from the stored chunk pairs of their edge." "explorer"
                    mapReader = component "Map reader" "Reads one version of the topic map and the neighbors of a thesis." "explorer"
                    llmAdapters = component "LLM adapters" "HTTP adapters of LLMProvider and Verifier." "explorer"
                }
                modelServer = container "Model server" "Query embeddings, reranking and sparse weights for the API, batch tools and evaluation, on a GPU or the CPU. Our own service over the in-process adapters by default, TEI or vLLM when throughput matters." "Python, FastAPI, explorer_models_local"
            }
            group "Data" {
                database = container "Database" "Catalog, chunks, indexes, map data and caches, one writer per schema." "PostgreSQL, pgvector" "Database"
                files = container "File storage" "Results of cluster jobs (index builds, map builds) with their manifests, kept for a repeated import, and PDFs for own text extraction. Used only by the batch tools." "File system" "Database"
            }
            group "Batch" {
                batchTools = container "Batch tools" "Synchronization with DSpace, chunking, index builds and imports, map builds. Started by cron on the serving node, heavy jobs on the cluster (SLURM) or MetaCentrum (PBS)." "Python, explorer_batch" {
                    commands = component "Batch commands" "CLI commands for synchronization, text extraction, chunking, index builds, cluster jobs and map builds. Cron starts the regular ones. Every run records its outcome." "explorer_batch"
                    harvester = component "Harvester" "Reads changed records from OAI-PMH and continues after a crash. Finds withdrawn records, which OAI does not mark." "explorer"
                    catalog = component "Catalog" "The only writer of the schema catalog: versions, metadata, access status, supervisors, twin groups, texts, runs of batch commands." "explorer"
                    extraction = component "Text extraction" "Takes the text file of DSpace, or extracts the text from the public PDF where that file is missing or empty. Cleans abstracts." "explorer"
                    chunker = component "Chunker" "The only writer of chunks. Splits texts and metadata into the chunks of one chunking." "explorer"
                    builders = component "Index builders" "Builders of dense, lexical and sparse indexes. Each adds what changed since its last build and deletes its entries of versions that are gone. The lexical builder detects the language of each chunk." "explorer"
                    jobs = component "Cluster jobs" "Submit heavy jobs with their input, fetch their results as files with manifests, import them into the database." "explorer_batch"
                    mapBuilder = component "Map builder" "Builds thesis vectors, the neighbor graph and the topic map, on the serving node or as a cluster job." "explorer_batch"
                    adapters = component "Model adapters" "The same HTTP adapters as in the API, for the embeddings and sparse weights of new chunks." "explorer"
                }
                evalTool = container "Evaluation tool" "Runs setups over an evaluation set on the computer of the maintainer or as a job on the cluster, writes TREC runs and scores them." "Python, explorer_eval"
            }
            group "Configuration" {
                setups = container "Setups" "Search setups: the step tree of a searcher, its parameters and index builds. A setup with a reported result is never edited." "TOML files in the repository" "Configuration"
                indexSpecs = container "Index specs and chunkings" "What each index is built from: a chunking, an encoder or analyzer, and the name of its builder." "TOML files in the repository" "Configuration"
                answerConfig = container "Overview, explanations and map builds" "Method, gates, LLM and prompts of the overview and of explanations, steps and parameters of map builds." "TOML files in the repository" "Configuration"
                deployConfig = container "Deployment configuration" "What one deployment serves: the default and fallback setup, the map version, the overview on or off, where the models run." "TOML file, secrets in environment variables" "Configuration"
            }
        }
        dspace = softwareSystem "DSpace UK" "Digital repository of Charles University, DSpace 6.4." "External"
        einfra = softwareSystem "e-INFRA CZ" "Academic OpenAI-compatible LLM API." "External"
        batch = softwareSystem "Batch compute" "MFF HPC cluster (SLURM, GPU nodes) or MetaCentrum (PBS)." "External"

        user -> explorer "Searches theses, browses the topic map, reads AI overviews" "HTTPS"
        operator -> explorer "Checks synchronization runs" "HTTPS"
        maintainer -> explorer "Defines and compares setups, runs evaluations" "CLI, HTTPS"
        apiClient -> explorer "Searches theses" "HTTPS, JSON"
        explorer -> dspace "Harvests metadata, access status and texts, searches through it for comparison" "OAI-PMH, HTTPS"
        explorer -> einfra "Generates overviews and explanations, judges relevance in evaluation" "OpenAI API"
        explorer -> batch "Runs its heavy batch jobs there (bulk embeddings, evaluation runs, map builds), fetches the results as files" "SSH, SLURM or PBS"

        user -> explorer.webUi "Searches theses, browses the topic map, reads AI overviews" "HTTPS"
        operator -> explorer.webUi "Checks synchronization runs on the operator page" "HTTPS"
        maintainer -> explorer.webUi "Compares two setups on the hidden comparison page" "HTTPS"
        maintainer -> explorer.batchTools "Starts index builds and heavy jobs" "CLI"
        maintainer -> explorer.batchTools.commands "Starts commands by hand" "CLI"
        maintainer -> explorer.evalTool "Runs evaluations" "CLI"
        apiClient -> explorer.proxy "Calls the public API" "HTTPS, JSON"

        explorer.webUi -> explorer.proxy "Loads its files and calls the API" "HTTPS, JSON"
        explorer.proxy -> explorer.api "Forwards API requests" "HTTP"
        explorer.api -> explorer.database "Reads the catalog, indexes and artifacts, writes caches" "SQL"
        explorer.api -> explorer.modelServer "Embeds queries, reranks candidates" "HTTP"
        explorer.api -> dspace "Searches through DSpace for the DSpace setup" "HTTPS"
        explorer.api -> einfra "Generates overviews and explanations" "HTTPS, OpenAI API"
        explorer.batchTools -> dspace "Harvests metadata, access status, texts and PDFs" "OAI-PMH, HTTPS"
        explorer.batchTools -> explorer.database "Writes the catalog, imports index builds, writes artifacts" "SQL"
        explorer.batchTools -> explorer.files "Stores and reads job results, manifests and PDFs" "File system"
        explorer.batchTools -> batch "Submits heavy jobs, fetches their results as files" "SSH, SLURM or PBS"
        explorer.batchTools -> einfra "Labels the clusters of the topic map" "HTTPS, OpenAI API"
        explorer.batchTools -> explorer.modelServer "Embeds new theses" "HTTP"
        explorer.api -> explorer.deployConfig "Reads at start"
        explorer.api -> explorer.setups "Reads and checks the setups it serves"
        explorer.api -> explorer.answerConfig "Reads the configuration of the overview and explanations"
        explorer.batchTools -> explorer.deployConfig "Reads at start"
        explorer.batchTools -> explorer.indexSpecs "Builds the chunkings and indexes they describe"
        explorer.batchTools -> explorer.answerConfig "Reads the configuration of map builds"
        explorer.evalTool -> explorer.deployConfig "Reads at start"
        explorer.evalTool -> explorer.setups "Runs the setups it is given"
        explorer.modelServer -> explorer.deployConfig "Reads which models and revisions to serve"
        explorer.proxy -> explorer.api.endpoints "Forwards API requests" "HTTP"
        explorer.api.endpoints -> explorer.api.loader "Looks up the setup"
        explorer.api.endpoints -> explorer.api.wrapper "Runs the search, asks for chunks"
        explorer.api.loader -> explorer.api.registry "Resolves names of steps and searchers"
        explorer.api.loader -> explorer.database "Reads the manifests of index builds" "SQL"
        explorer.api.loader -> explorer.setups "Reads and checks the setups"
        explorer.api.loader -> explorer.deployConfig "Takes the default and the fallback setup"
        explorer.api.wrapper -> explorer.api.safety "Checks the query first"
        explorer.api.wrapper -> explorer.api.pipeline "Searches"
        explorer.api.wrapper -> explorer.api.dspaceSearcher "Searches"
        explorer.api.wrapper -> explorer.api.analyzer "Analyzes the query once"
        explorer.api.wrapper -> explorer.api.guard "Filters the results"
        explorer.api.wrapper -> explorer.api.ranking "Selects chunks of a thesis on request"
        explorer.api.wrapper -> explorer.database "Caches results for a few minutes" "SQL"
        explorer.api.guard -> explorer.database "Reads access status and versions" "SQL"
        explorer.api.pipeline -> explorer.api.sources "Runs the leaf steps"
        explorer.api.pipeline -> explorer.api.ranking "Runs the inner steps"
        explorer.api.analyzer -> explorer.api.adapters "Embeds the query"
        explorer.api.sources -> explorer.database "Searches index builds" "SQL"
        explorer.api.sources -> explorer.api.dspaceSearcher "Runs another searcher as a leaf"
        explorer.api.sources -> explorer.api.adapters "Gets sparse weights of the query"
        explorer.api.ranking -> explorer.database "Reads chunks for passage selection" "SQL"
        explorer.api.ranking -> explorer.api.adapters "Reranks candidates"
        explorer.api.adapters -> explorer.modelServer "Calls the models" "HTTP"
        explorer.api.dspaceSearcher -> dspace "Searches DSpace" "HTTPS"
        explorer.proxy -> explorer.api.answerEndpoints "Forwards API requests" "HTTP"
        explorer.api.answerEndpoints -> explorer.api.overview "Asks for an overview"
        explorer.api.answerEndpoints -> explorer.api.explanations "Asks for an explanation"
        explorer.api.answerEndpoints -> explorer.api.mapReader "Asks for the map and neighbors"
        explorer.api.overview -> explorer.api.wrapper "Gets the results of the same search"
        explorer.api.overview -> explorer.api.gates "Checks before and after generation"
        explorer.api.overview -> explorer.api.adapters "Scores chunks with the reranker"
        explorer.api.overview -> explorer.api.llmAdapters "Generates the answer, verifies claims"
        explorer.api.overview -> explorer.database "Caches overviews" "SQL"
        explorer.api.overview -> explorer.answerConfig "Reads its method, gates and LLM"
        explorer.api.explanations -> explorer.answerConfig "Reads its explainer and LLM"
        explorer.api.explanations -> explorer.api.llmAdapters "Generates and verifies explanations"
        explorer.api.explanations -> explorer.database "Reads chunk pairs, caches explanations" "SQL"
        explorer.api.mapReader -> explorer.database "Reads artifacts" "SQL"
        explorer.api.mapReader -> explorer.api.guard "Hides theses withdrawn since the map build"
        explorer.api.explanations -> explorer.api.guard "Checks both theses first"
        explorer.api.llmAdapters -> einfra "Calls the LLM" "HTTPS, OpenAI API"
        explorer.batchTools.commands -> explorer.batchTools.catalog "Records every run"
        explorer.batchTools.commands -> explorer.batchTools.harvester "Runs synchronization"
        explorer.batchTools.commands -> explorer.batchTools.extraction "Runs text extraction"
        explorer.batchTools.commands -> explorer.batchTools.chunker "Runs chunking"
        explorer.batchTools.commands -> explorer.batchTools.builders "Runs index builds and updates"
        explorer.batchTools.commands -> explorer.batchTools.jobs "Submits heavy jobs, imports their results"
        explorer.batchTools.commands -> explorer.batchTools.mapBuilder "Runs map builds"
        explorer.batchTools.harvester -> dspace "Harvests changed records, checks for withdrawn ones" "OAI-PMH, HTTPS"
        explorer.batchTools.harvester -> explorer.batchTools.catalog "Records new, changed and withdrawn versions"
        explorer.batchTools.extraction -> dspace "Downloads text files, and PDFs where needed" "HTTPS"
        explorer.batchTools.extraction -> explorer.files "Keeps downloaded PDFs" "File system"
        explorer.batchTools.extraction -> explorer.batchTools.catalog "Stores texts and abstracts"
        explorer.batchTools.catalog -> explorer.database "Writes the schema catalog" "SQL"
        explorer.batchTools.chunker -> explorer.database "Reads texts of changed versions, writes and deletes chunks" "SQL"
        explorer.batchTools.builders -> explorer.database "Reads changes and chunks, writes index builds" "SQL"
        explorer.batchTools.builders -> explorer.batchTools.adapters "Embeds chunks"
        explorer.batchTools.builders -> explorer.indexSpecs "Build what each index spec describes"
        explorer.batchTools.chunker -> explorer.indexSpecs "Splits texts as each chunking describes"
        explorer.batchTools.mapBuilder -> explorer.answerConfig "Reads the configuration of the map build"
        explorer.batchTools.adapters -> explorer.modelServer "Calls the models" "HTTP"
        explorer.batchTools.jobs -> batch "Submits jobs, fetches their results" "SSH, SLURM or PBS"
        explorer.batchTools.jobs -> explorer.files "Stores results with manifests, reads them for import" "File system"
        explorer.batchTools.jobs -> explorer.database "Imports full index builds and map builds" "SQL"
        explorer.batchTools.mapBuilder -> explorer.database "Reads chunk vectors, writes artifacts" "SQL"
        explorer.batchTools.mapBuilder -> einfra "Labels the clusters of the topic map" "HTTPS, OpenAI API"
        explorer.evalTool -> explorer.database "Runs setups against the indexes" "SQL"
        explorer.evalTool -> einfra "Judges relevance" "HTTPS, OpenAI API"
        explorer.evalTool -> explorer.modelServer "Embeds queries, reranks candidates" "HTTP"
        explorer.evalTool -> dspace "Searches through DSpace for the DSpace setup" "HTTPS"
        explorer.evalTool -> batch "Runs evaluations at full scale as jobs" "SSH, SLURM or PBS"

        prototype = deploymentEnvironment "Prototype" {
            serving = deploymentGroup "Serving"
            jobs = deploymentGroup "Cluster jobs"

            deploymentNode "Web browser" "The browser of a user." "" {
                containerInstance explorer.webUi serving
            }
            servingNode = deploymentNode "Serving node" "No fixed machine. One Linux machine, with or without a GPU." "Linux, Docker Compose" {
                containerInstance explorer.proxy serving
                containerInstance explorer.api serving
                containerInstance explorer.modelServer serving
                containerInstance explorer.database serving
                containerInstance explorer.files serving
                containerInstance explorer.batchTools serving
            }
            cluster = deploymentNode "MFF HPC cluster" "Heavy batch jobs, time limits from 12 hours to 7 days. A job brings its own model server, and its own PostgreSQL for scaling tests and full evaluations. MetaCentrum with PBS is the fallback." "SLURM" {
                deploymentNode "GPU node" "A100, H100 or L40." "Podman or Apptainer" {
                    containerInstance explorer.batchTools jobs
                    containerInstance explorer.evalTool jobs
                    containerInstance explorer.modelServer jobs
                    containerInstance explorer.database jobs
                }
            }

            servingNode -> cluster "Submits heavy jobs with their input, fetches their results as files" "SSH, SLURM"
        }

        development = deploymentEnvironment "Development" {
            deploymentNode "Computer of the maintainer" "Windows 11, no NVIDIA GPU. The vectors of chunks come from the cluster, and the models inside the programs embed queries on the CPU." "Docker Compose" {
                containerInstance explorer.webUi
                containerInstance explorer.proxy
                containerInstance explorer.api
                containerInstance explorer.database
                containerInstance explorer.files
                containerInstance explorer.batchTools
                containerInstance explorer.evalTool
            }
        }
    }

    views {
        properties {
            "c4plantuml.tags" "true"
        }

        systemContext explorer "context" {
            include *
            autoLayout lr
        }

        container explorer "containers" {
            title "Containers: overview"
            include *
            exclude "explorer.api -> dspace"
            exclude "explorer.evalTool -> dspace"
            exclude "maintainer -> explorer.webUi"
            exclude "explorer.evalTool -> batch"
            exclude "explorer.evalTool -> explorer.modelServer"
            exclude "explorer.batchTools -> einfra"
            exclude "explorer.evalTool -> einfra"
            exclude "explorer.api -> explorer.deployConfig"
            exclude "explorer.batchTools -> explorer.deployConfig"
            exclude "explorer.evalTool -> explorer.deployConfig"
            exclude "explorer.evalTool -> explorer.setups"
            autoLayout lr
        }

        container explorer "containers-serving" {
            title "Containers: serving queries"
            include user operator maintainer apiClient
            include explorer.webUi explorer.proxy explorer.api explorer.modelServer explorer.database
            include explorer.setups explorer.answerConfig explorer.deployConfig
            include einfra dspace
            autoLayout lr
        }

        container explorer "containers-batch" {
            title "Containers: batch work"
            include maintainer
            include explorer.batchTools explorer.database explorer.files explorer.modelServer
            include explorer.indexSpecs explorer.answerConfig explorer.deployConfig
            include dspace einfra batch
            autoLayout lr
        }

        component explorer.api "components-search" {
            title "Components: search in the API"
            include explorer.proxy explorer.database explorer.modelServer dspace explorer.setups explorer.deployConfig
            include explorer.api.endpoints explorer.api.loader explorer.api.registry explorer.api.wrapper explorer.api.safety explorer.api.guard explorer.api.pipeline explorer.api.analyzer explorer.api.sources explorer.api.ranking explorer.api.dspaceSearcher explorer.api.adapters
            exclude "explorer.api.loader -> explorer.database"
            exclude "explorer.api.wrapper -> explorer.database"
            autoLayout lr
        }

        component explorer.api "components-overview" {
            title "Components: overview, explanations and map in the API"
            include explorer.proxy explorer.database explorer.modelServer einfra explorer.answerConfig
            include explorer.api.answerEndpoints explorer.api.overview explorer.api.gates explorer.api.explanations explorer.api.mapReader explorer.api.llmAdapters explorer.api.wrapper explorer.api.guard explorer.api.adapters
            exclude "explorer.api.wrapper -> explorer.database"
            exclude "explorer.api.wrapper -> explorer.api.guard"
            exclude "explorer.api.guard -> explorer.database"
            autoLayout lr
        }

        component explorer.batchTools "components-sync" {
            title "Components: synchronization and texts"
            include maintainer explorer.database explorer.files dspace explorer.indexSpecs
            include explorer.batchTools.commands explorer.batchTools.harvester explorer.batchTools.catalog explorer.batchTools.extraction explorer.batchTools.chunker
            autoLayout lr
        }

        component explorer.batchTools "components-index" {
            title "Components: embeddings, index and map builds"
            include maintainer explorer.database explorer.files explorer.modelServer einfra batch explorer.indexSpecs explorer.answerConfig
            include explorer.batchTools.commands explorer.batchTools.builders explorer.batchTools.jobs explorer.batchTools.mapBuilder explorer.batchTools.adapters
            autoLayout lr
        }

        container explorer "containers-evaluation" {
            title "Containers: evaluation"
            include maintainer
            include explorer.evalTool explorer.database explorer.modelServer
            include explorer.setups explorer.deployConfig
            include dspace einfra batch
            autoLayout lr
        }

        dynamic explorer.api "runtime-query" {
            title "Runtime: a query with the default setup"
            explorer.proxy -> explorer.api.endpoints "Forwards the query and the filters"
            explorer.api.endpoints -> explorer.api.loader "Takes the searcher of the default setup"
            explorer.api.endpoints -> explorer.api.wrapper "Runs the search"
            explorer.api.wrapper -> explorer.api.safety "Checks the query"
            explorer.api.wrapper -> explorer.api.analyzer "Analyzes the query once"
            explorer.api.analyzer -> explorer.api.adapters "Embeds the query"
            explorer.api.adapters -> explorer.modelServer "Calls the encoder"
            explorer.api.wrapper -> explorer.api.pipeline "Searches with the analyzed query"
            explorer.api.pipeline -> explorer.api.sources "Runs the candidate sources in parallel"
            explorer.api.sources -> explorer.database "Searches the index builds"
            explorer.api.pipeline -> explorer.api.ranking "Runs the inner steps of the tree"
            explorer.api.ranking -> explorer.api.adapters "Reranks the top candidates"
            explorer.api.adapters -> explorer.modelServer "Calls the reranker"
            explorer.api.wrapper -> explorer.database "Caches the result for a few minutes"
            explorer.api.wrapper -> explorer.api.guard "Drops what is not public now"
            explorer.api.guard -> explorer.database "Reads access status and versions"
            autoLayout lr
        }

        dynamic explorer "runtime-new-thesis" {
            title "Runtime: a new thesis from DSpace to a search result"
            explorer.batchTools -> dspace "Harvests the new record and its text file"
            explorer.batchTools -> explorer.database "Records the version, its text and its chunks"
            explorer.batchTools -> explorer.modelServer "Embeds the new chunks"
            explorer.batchTools -> explorer.database "Adds them to the index builds, updates the manifests"
            explorer.api -> explorer.database "Reads the manifests again, uses the new snapshot"
            user -> explorer.webUi "Searches"
            explorer.webUi -> explorer.proxy "Calls the API"
            explorer.proxy -> explorer.api "Forwards the query"
            explorer.api -> explorer.modelServer "Embeds the query, reranks"
            explorer.api -> explorer.database "Finds the thesis in the index builds"
            autoLayout lr
        }

        dynamic explorer "runtime-withdrawn" {
            title "Runtime: a thesis withdrawn from DSpace"
            explorer.batchTools -> dspace "Finds in the periodic full run that its page answers 404"
            explorer.batchTools -> explorer.database "Marks the thesis as withdrawn in the catalog"
            user -> explorer.webUi "Searches or opens the map"
            explorer.webUi -> explorer.proxy "Calls the API"
            explorer.proxy -> explorer.api "Forwards the request"
            explorer.api -> explorer.database "Drops the thesis from results and caches, lists it as hidden with the map"
            explorer.batchTools -> explorer.database "Deletes its text, chunks and index entries in the next runs"
            autoLayout lr
        }

        dynamic explorer "runtime-evaluation" {
            title "Runtime: an evaluation run"
            maintainer -> explorer.evalTool "Starts eval run with a setup and a version of the evaluation set"
            explorer.evalTool -> explorer.database "Runs the setup on every query against the index builds of the corpus of the set"
            explorer.evalTool -> explorer.modelServer "Embeds the queries, reranks"
            explorer.evalTool -> dspace "Searches DSpace, for the DSpace setup only"
            autoLayout lr
        }

        dynamic explorer.api "runtime-overview" {
            title "Runtime: an overview"
            explorer.proxy -> explorer.api.answerEndpoints "Asks for the overview of a query"
            explorer.api.answerEndpoints -> explorer.api.overview "Asks for an overview"
            explorer.api.overview -> explorer.api.wrapper "Gets the result and the analyzed query of the same search"
            explorer.api.overview -> explorer.database "Looks for a cached overview"
            explorer.api.overview -> explorer.api.adapters "Scores the chunks with the reranker"
            explorer.api.adapters -> explorer.modelServer "Calls the reranker"
            explorer.api.overview -> explorer.api.gates "First gate and safety gate on the chunks"
            explorer.api.overview -> explorer.api.llmAdapters "Writes the answer with citations"
            explorer.api.llmAdapters -> einfra "Calls the LLM"
            explorer.api.overview -> explorer.api.llmAdapters "Verifies each claim"
            explorer.api.llmAdapters -> einfra "Calls the LLM"
            explorer.api.overview -> explorer.api.gates "Second gate and safety gate on the answer"
            explorer.api.overview -> explorer.database "Caches the overview"
            autoLayout lr
        }

        dynamic explorer.api "runtime-explanation" {
            title "Runtime: an explanation of a neighbor edge"
            explorer.proxy -> explorer.api.answerEndpoints "Asks why two theses are neighbors"
            explorer.api.answerEndpoints -> explorer.api.explanations "Asks for an explanation"
            explorer.api.explanations -> explorer.database "Looks for a cached explanation"
            explorer.api.explanations -> explorer.api.guard "Checks both theses"
            explorer.api.explanations -> explorer.database "Reads the chunk pairs of the edge"
            explorer.api.explanations -> explorer.api.llmAdapters "Generates and verifies the explanation"
            explorer.api.llmAdapters -> einfra "Calls the LLM"
            explorer.api.explanations -> explorer.database "Caches the explanation"
            autoLayout lr
        }

        deployment explorer "Prototype" "deployment-prototype" {
            title "Deployment: prototype"
            include *
            autoLayout lr
        }

        deployment explorer "Development" "deployment-development" {
            title "Deployment: development"
            include *
            autoLayout lr
        }

        styles {
            element "Person" {
                shape Person
                background #08427b
                color #ffffff
            }
            element "Software System" {
                background #1168bd
                color #ffffff
            }
            // C4-PlantUML lets a style of the tag Container beat every other tag, so containers take the style of Element.
            element "Element" {
                background #438dd5
                color #ffffff
            }
            element "Deployment Node" {
                background #ffffff
                color #444444
                stroke #444444
            }
            element "Component" {
                background #85bbf0
                color #000000
            }
            element "Database" {
                shape Cylinder
            }
            element "Configuration" {
                shape Folder
                background #f2c14e
                color #000000
            }
            element "External" {
                background #999999
                color #ffffff
            }
        }
    }
}
